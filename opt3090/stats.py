import json, sys, statistics as st, hashlib
rows = [json.loads(l) for l in sys.stdin if l.strip()]
res = [r for r in rows if "tokens" in r][1:]  # drop warmup
dec = [(len(r["tokens"]) - 1) / r["decode_seconds"] for r in res]
for r, d in zip(res, dec):
    print(f'  n={len(r["tokens"])} prompt={r["prompt_tokens"]} prefill={r["prefill_seconds"]*1e3:.1f}ms '
          f'first={r["first_seconds"]*1e3:.1f}ms decode={d:.2f} tok/s')
print(f'MEDIAN decode={st.median(dec):.2f} tok/s (min {min(dec):.2f} max {max(dec):.2f}) '
      f'prefill={st.median([r["prefill_seconds"] for r in res])*1e3:.1f}ms ttft={st.median([r["first_seconds"] for r in res])*1e3:.1f}ms')
print("TOKENS_SHA", hashlib.sha1(json.dumps([r["tokens"] for r in res]).encode()).hexdigest()[:12])
