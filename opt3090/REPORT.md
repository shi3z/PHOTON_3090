# PHOTON (Inkling2-mini) RTX 3090 高速化レポート

## 条件
- RTX 3090 (sm_86, 24GB), driver 580.173.02, CUDA 13.0, gcc 15.2, i7-14700K
- llama.cpp 527b67126 (~/llama.cpp-photon, build-photon-cuda, arch 86, CUDA graphs 有効)
- モデル・量子化・チャンクサイズ (512)・プロンプト・生成長・greedy サンプリングは変更していない
- decode.jsonl: 30 トークンのプロンプト、512 トークン生成、warmup 1 回 + 5 回の中央値
- long.jsonl: 32,938 トークンのプロンプト、64 トークン生成、5 回の中央値

## 結果 (E2E)
| 項目 | baseline | 第1ラウンド | 第2ラウンド (現在) | baseline 比 |
|---|---:|---:|---:|---:|
| 短プロンプトの decode tok/s | 85.56 | 93.90 | 100.74 | 1.177x |
| 32K プロンプトの decode tok/s | 88.18 | 96.47 | 103.68 | 1.176x |
| 32K プロンプトの prefill | 468 ms | 299 ms | 297 ms | 0.63x |
| 32K プロンプトの TTFT | 520 ms | 351 ms | 346 ms | 0.67x |
| 短プロンプトの TTFT | ~110 ms | 109 ms | 107 ms | 変化なし |

- 生成トークンは baseline と一致: 短プロンプト SHA 4c245a7b51c7、32K プロンプト SHA 2e47f2b630e6。どのラウンドでも同じ。
- 32K プロンプトの baseline 値と SHA は、原版 worker と同じライブラリ (Q8_0 rows 無効) での計測。
- baseline の 85.56 tok/s は、第1ラウンド開始時に未改変の llama.cpp で計測した値。

## カーネル単位 (nsys, 1 トークンあたりの GPU カーネル時間)
- 合計: 10.69 ms → 9.84 ms (第1ラウンド) → 9.52 ms (第2ラウンド)
- 第2ラウンド
  - カーネル数: 約 2,900 → 2,182/トークン
  - D2D memcpy (9,216 B): 198 回 → 0 回/トークン。memcpy は合計 372 us/トークンでカーネル時間の表に出ていなかった。
  - quantize_q8_1: 287 回 → 153 回/トークン
- 第2ラウンドの Q8_0 dense mat-vec (1 行/ブロック → 2 行/ブロック, us/call)
  - 3072 行: 11.93 → 10.87
  - 2304 行: 10.83 → 10.43
  - 1024 行: 5.31 → 4.84
  - 出力 201024 行: 575 → 557
  - expert 8 個: 46.3 → 41.0
- depth_mix: 7.26 us → 2.96 us/call
  - 新カーネルは REG 154、LOCAL 0
  - 全データを一度レジスタにロードし、2 パス目はレジスタを再利用する。加算順序は同一なので bit-exact。
- NVFP4 expert mat-vec (mul_mat_vec_nvfp4_id_flat): gate_up は 34.5 us、down は 20.6 us
  - 新カーネルは REG 96、LOCAL 0
  - 全ロードを先に発行してからまとめて計算する。

## 変更点
1. llama.cpp `ggml-cuda/inkling2.cu`: `depth_mix_f32_cached`。厳密 (exact)。
2. llama.cpp `ggml-cuda/mmvq.cu`: `mul_mat_vec_nvfp4_id_flat`
   - 1 トークンの MoE 時に使う。既定で有効、`GGML_CUDA_NVFP4_FLAT=0` で無効化できる。
   - 生成トークンは一致を確認済み。
3. llama.cpp `ggml-cuda/mmvq.cu`: `mul_mat_vec_q8_0_rows`
   - 既定は無効。`GGML_CUDA_Q8_0_ROWS=1` で有効化する。
   - 加算順序が変わり、greedy 出力が変化するため近似扱い (下の「失敗・不採用」を参照)。
4. PHOTON `convert_unlock.cpp`
   - greedy argmax を 8 本並列の最大値探索 (`first_max`) に置き換え。std::max_element と同じ結果になることを NaN を含む 2000 ケースで確認。
   - embedding 参照を mmap 化し、スレッドセーフにした。
5. PHOTON `hiergen_model.h`
   - チャンク要約を並列計算にした。`PHOTON_SUMMARY_THREADS` で制御でき、既定は min(コア数, 16)。coarse への投入順序とバッチ構成は従来と同じ。
   - local session への token append を 1 回にまとめた。prefix、recovered、instr、current の 4 つで、prefill 時と rollover 時の両方が対象。
6. `tests/test-backend-ops.cpp`: Inkling2 の形状 (K=1152/2304/3072, N=1, 128 experts / 8 used) のテストを追加。

### 第2ラウンドの変更 (すべて計算結果が bit 単位で変わらない変更)
| 変更 | decode tok/s (短プロンプト) | トークン |
|---|---:|---|
| 開始時 | 93.90 | 4c245a7b |
| 7. mix() の行分割を転置 1 回 + view に変更 | 97.24 | 一致 |
| 8. q8_1 量子化の再利用 (off 96.80 → on 98.69 で A/B) | 98.69 | 一致 |
| 9. Q8_0 mat-vec を 2 行/ブロックに | 100.85 | 一致 |
| 10. 行範囲の修正 (下記) を含む最終 | 100.74 | 一致 |

7. llama.cpp `src/models/inkling2.cpp`
   - 問題: `mix()` の結果 [n_queries, n_embd] から各行を取り出す `ggml_cont(view)` が、4 バイト幅 × 2304 行の cudaMemcpy2DAsync になっていた。1 トークンあたり 198 回、合計 372 us。
   - 変更: 1 トークン時は 1 回の転置コピーと連続 view で取り出す。query が 1 個 (SWA 層) ならコピーしない。
   - 値のコピーなので結果は同一。prefill (複数トークン) は従来経路のまま。
8. llama.cpp `ggml-cuda/{common.cuh,ggml-cuda.cu,mmvq.cu}`
   - 同じ入力テンソルへの mat-vec の q8_1 量子化結果を、1 回の graph compute 内で再利用する。例: SWA 層の wq/wk/wv/attn_rel/wqkv_gate。
   - 8 スロット × 64 KB の常駐バッファを使う。compute ごとにリセットし、stream 0 のみで使う。
   - 量子化結果は同一なので結果も同一。`GGML_CUDA_Q8_1_CACHE=0` で無効化できる。
9. llama.cpp `ggml-cuda/mmvq.cu`
   - Ampere 以降 (GENERIC テーブル) の Q8_0・1 列で 2 行/ブロックにした。
   - 各行のスレッド割り当て・加算順序・warp 縮約は 1 行/ブロックと同じ。
10. llama.cpp `ggml-cuda/mmvq.cu`: 行範囲の修正 (既存バグの修正を含む)
    - 既存バグ: 複数行/ブロックで MUL_MAT_ID の書き込み範囲判定に `stride_col_dst` (= m × n_used) を使っていた。このため範囲外の行が隣の expert スロットの出力に書き込まれ、ブロック間でレースしていた。
    - 既存の small-K 経路 (K<1024、rows=nwarps) で MUL_MAT_ID q8_0 (4 experts / 2 used) が間欠的に FAIL していたのはこれが原因。未改変の mmvq.cu でも再現を確認した。
    - 修正: 行数として `stride_channel_dst` (= m) を使う。範囲外の行は読み出しもせず (ブロック先頭行を読む)、書き込まない。

### prefill の内訳 (32K プロンプト)
| 段階 | prefill |
|---|---:|
| baseline | 468.6 ms |
| append をまとめた後 | 398.9 ms |
| 要約を 16 スレッドで並列化した後 | 298.8 ms |

スレッド数ごとの prefill: 1 スレッドで 399 ms、4 で 322 ms、8 で 312 ms、16 で 299 ms。

## 正しさの検証
- test-backend-ops (CPU 比 NMSE)
  - 第1ラウンド: MUL_MAT q8_0 の 12 形状、MUL_MAT_ID q8_0/nvfp4 の 6 形状、DEPTH_MIX の 44 ケースがすべて pass。新カーネルの有効・無効の両方で pass。nsys で新カーネルが実際に実行されたことを確認済み。
  - 第2ラウンド: MUL_MAT 全 2,895 件、MUL_MAT_ID 全 1,116 件が pass。奇数行 (m=1/33/2305) と K=256/1152 のケースを追加した。
- compute-sanitizer
  - memcheck は 0 errors。対象は q8_0 n=1 の MUL_MAT 36 件と MUL_MAT_ID 21 件、NVFP4 flat、depth_mix、Q8_0 rows (有効化して実行)。
  - racecheck は 0 hazards。
- E2E: 短プロンプト・32K プロンプトとも greedy トークン列が baseline と完全一致。
- 未測定
  - logits の bit 一致。第1ラウンドで append をまとめたことでバッチ構成が変わるため、ロジットが bit 一致する保証はない。トークン一致のみ確認した。第2ラウンドの変更は単体では bit 同一の設計。
  - greedy 以外の品質評価。
  - ncu のハードウェアカウンタ (権限 ERR_NVGPUCTRPERM のため取得していない。権限変更もしていない)。
  - perf による CPU プロファイル (perf_event_paranoid=4 のため)。

## 失敗・不採用
- Q8_0 rows カーネル
  - E2E 効果は +0.9% のみ。
  - 32K プロンプトの出力が 27 トークン目で分岐した。CPU 比の数値テストは pass しており、バグではなく加算順序の差と判断。
  - 形状を限定した版では短プロンプトでも分岐した。
  - 「速度のために出力を変えない」方針に従い、既定では無効にした。
  - K=3072 と幅の狭い dense 形状では、既存カーネルより遅かった。
- NVFP4 の nwarps (1/2/4/8) と 1 warp あたりの行グループ数 (M=2)
  - M=2 はレジスタ 182〜255 で遅い。4 warps・M=1 を採用。

### 第2ラウンドで不採用 (すべて元に戻した)
- `attn_rel_bias` の pad を積側に移す
  - 全経路に適用すると短プロンプトのトークンが変化した (cuBLAS の形状差)。
  - 1 トークン時だけにするとトークンは一致したが、速度差なし (97.15 vs 97.24)。
- NVFP4 expert カーネルの shared memory ステージング (16 B ロード、演算は同一): 遅くなった (98.69 → 96.86)。
- loop_ctrl の全ロード先行発行: カーネル時間 3.76→3.64 us、3.00→2.87 us で E2E はノイズ内。
- loop_ctrl down/up を 1 起動に融合 (up ブロックがカウンタ待ち): 16 us/call と大幅に遅くなった (90.3 tok/s)。nanosleep 入りの待ちでも同じ。
- rollover 時の prefix latent を 1 バッチ化 (最後の 1 latent の単独 step を省く): トークンが変化し、効果は prefill -12 ms のみ。
- Q8_0 を 4 行/ブロック: 2 行より速くならなかった (100.53 tok/s)。
- ホスト側の調査
  - グラフ再利用は 2,500 トークン中 2,477 回で効いていた。
  - can_reuse 判定は 1 回 0.3 us 程度 (平均 45 us に見えたのは rollover 時の再構築を平均に含めていたため)。
  - 主要なホスト待ちは logits コピー (31 us) と argmax で、GPU sampler 化しても見込みは 0.5% 程度のため見送った。

## 残るボトルネック (1 トークンあたり、第2ラウンド後、nsys 下で wall 9.88 ms / kernel 9.52 ms)
- NVFP4 expert: gate_up は 1.52 ms (~690 GB/s)、down は 0.90 ms (~580 GB/s)。
- Q8_0 dense mat-vec: 約 2.0 ms。出力層は 557 us。
- 小カーネル群は 1 回 1.3〜3.7 us の固定コストが主。
  - rms_norm: 165 回で 379 us
  - loop_ctrl: 646 us
  - depth_mix: 258 us
  - short_conv: 391 us
  - quantize_q8_1: 153 回で 196 us
  - l2_clip、pad など
- 512 トークンごとの rollover による local re-prefill。
- ここから先の改善の多くは、縮約順序の変更 (rms_norm のブロックサイズなど) やバッチ構成の変更を伴い、bit 同一ではなくなる。

## 再現
```
# llama.cpp
cd ~/llama.cpp-photon && git apply <this repo>/opt3090/llama.cpp-photon-opt.patch
cmake --build build-photon-cuda --target llama test-backend-ops -j
# PHOTON (変更はこのリポジトリの src/ にコミット済み)
cd <this repo>
python build.py --llama-source ../llama.cpp-photon --llama-lib ../llama.cpp-photon/build-photon-cuda/bin --cuda-lib /usr/local/cuda/lib64
# 計測
cd opt3090 && ./run.sh   # decode.jsonl / long.jsonl は photon-core serve-internal の入力 (config 行 + リクエスト行)。ローカルパスを含むため同梱していない
./run.sh "" decode.jsonl && ./run.sh "" long.jsonl
./run.sh ./photon-core.base decode.jsonl   # 原版 worker
./kprof.sh final 25                        # nsys でカーネル内訳
# 正しさ
build-photon-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT
build-photon-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID
# A/B (第2ラウンド)
GGML_CUDA_Q8_1_CACHE=0 ./run.sh "" decode.jsonl
```
