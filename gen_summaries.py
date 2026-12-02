"""GLAS-Clin 3단계: 추출 모델(Qwen)과 다른 계열 LLM으로 퇴원요약지를 쓴다. 서버 180 GPU1 전용.

usage: CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 python gen_summaries.py --model <path> \
           --prompts data/pilot/gen_prompts.parquet --out data/pilot/notes_<tag>.parquet [--quant fp8]
출력은 aSOFA 추출기 입력 형식(hadm_id, text)이다.
"""
import argparse
import time

import pandas as pd
from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default=None)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", default=None, help="이 case_id만 생성 (재생성용)")
    args = ap.parse_args()

    df = pd.read_parquet(args.prompts)
    if args.ids:
        keep = {int(x) for x in open(args.ids).read().split()}
        df = df[df.case_id.isin(keep)]
    llm = LLM(model=args.model, quantization=args.quant, max_model_len=args.max_model_len,
              gpu_memory_utilization=0.90, max_num_seqs=64, trust_remote_code=True)
    sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=2500, seed=args.seed)
    t0 = time.time()
    outs = llm.chat([[{"role": "user", "content": p}] for p in df.prompt], sp)
    texts = [o.outputs[0].text.strip() for o in outs]
    pd.DataFrame({"hadm_id": df.case_id, "text": texts,
                  "finish": [o.outputs[0].finish_reason for o in outs]}).to_parquet(args.out)
    print(f"n={len(df)} sec={time.time() - t0:.0f} truncated={sum(o.outputs[0].finish_reason == 'length' for o in outs)}")


if __name__ == "__main__":
    main()
