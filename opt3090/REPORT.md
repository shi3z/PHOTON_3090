# PHOTON (Inkling2-mini) RTX 3090 高速化レポート

## 条件
- RTX 3090 (sm_86, 24GB), driver 580.173.02, CUDA 13.0, gcc 15.2, i7-14700K
- llama.cpp 527b67126 (~/llama.cpp-photon, build-photon-cuda, arch 86, CUDA graphs 有効)
- モデル・量子化・チャンクサイズ (512)・プロンプト・生成長・greedy サンプリングは変更していない
- decode.jsonl: 30 トークンのプロンプト、512 トークン生成、warmup 1 回 + 5 回の中央値
- long.jsonl: 32,938 トークンのプロンプト、64 トークン生成、5 回の中央値

## 結果 (E2E)
| 項目 | baseline | final | 比 |
|---|---:|---:|---:|
| 短プロンプトの decode tok/s | 85.56 | 93.90 | 1.097x |
| 32K プロンプトの decode tok/s | 88.18 | 96.47 | 1.094x |
| 32K プロンプトの prefill | 468 ms | 299 ms | 0.64x |
| 32K プロンプトの TTFT | 520 ms | 351 ms | 0.67x |
| 短プロンプトの TTFT | ~110 ms | 109 ms | 変化なし |

- 生成トークンは baseline と一致: 短プロンプト SHA 4c245a7b51c7、32K プロンプト SHA 2e47f2b630e6。
- 32K プロンプトの baseline 値と SHA は、原版 worker と同じライブラリ (Q8_0 rows 無効) での計測。

## カーネル単位 (nsys, 1 トークンあたりの GPU カーネル時間)
- 合計: 10.69 ms → 9.84 ms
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

### prefill の内訳 (32K プロンプト)
| 段階 | prefill |
|---|---:|
| baseline | 468.6 ms |
| append をまとめた後 | 398.9 ms |
| 要約を 16 スレッドで並列化した後 | 298.8 ms |

スレッド数ごとの prefill: 1 スレッドで 399 ms、4 で 322 ms、8 で 312 ms、16 で 299 ms。

## 正しさの検証
- test-backend-ops (CPU 比 NMSE)
  - MUL_MAT q8_0 の 12 形状、MUL_MAT_ID q8_0/nvfp4 の 6 形状、DEPTH_MIX の 44 ケースがすべて pass。
  - 新カーネルの有効・無効の両方で pass。nsys で新カーネルが実際に実行されたことを確認済み。
- compute-sanitizer: memcheck は 0 errors、racecheck は 0 hazards。対象は Q8_0 rows (有効化して実行)、NVFP4 flat、depth_mix。
- E2E: 短プロンプト・32K プロンプトとも greedy トークン列が baseline と完全一致。
- 未測定
  - logits の bit 一致。append をまとめたことでバッチ構成が変わるため、ロジットが bit 一致する保証はない。トークン一致のみ確認した。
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

## 残るボトルネック (1 トークンあたり)
- NVFP4 expert: gate_up は 1.5 ms (~690 GB/s)、down は 0.9 ms (~580 GB/s)。帯域上限 (936 GB/s) まで余地がある。
- 出力 Q8_0 matmul: 575 us。帯域上限に到達済み。
- rms_norm (165 回で 380 us)、quantize_q8_1 (287 回で 373 us)。同じ入力を繰り返し量子化している。融合の余地がある。
- loop_ctrl: 約 635 us。
- ホスト側のグラフ構築: 約 156 us。
- 512 トークンごとの rollover による local re-prefill: 約 214 ms。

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
build-photon-cuda/bin/test-backend-ops -b CUDA0 -o MUL_MAT_ID -p "n_mats=128"
```
