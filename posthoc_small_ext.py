"""사후 분석(2026-11-29): 작은 모델을 07 사전등록과 같은 설정으로 다시 학습해 MIMIC 잠금 절반과 한림 외부 코호트(비중환자실 2,424)에 적용한다.

train_small.py(동결)는 고치지 않고 함수만 가져온다. 예측 확률을 csv로 남기고 집계와 추론 시간만 출력한다(노트 원문 출력 없음).

usage: python posthoc_small_ext.py --teacher labeller --labels data/small/cmp/s6v2.jsonl --train data/mimic_pool/small_train.parquet \
           --out-dir data/small_ext
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_small import batches, encode, teacher_label

EVALS = {"mimic": "data/gold_locked/gold_locked_notes.parquet", "hallym": "data/hallym_nonicu/notes.parquet"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, choices=["labeller", "same_question", "single_agent"])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    recs = {r["hadm_id"]: r for r in map(json.loads, open(args.labels))}
    tr = pd.read_parquet(args.train)
    tr = tr.assign(y=[teacher_label(args.teacher, recs[h]) if h in recs else None for h in tr.hadm_id]).dropna(subset=["y"])
    tok = AutoTokenizer.from_pretrained(args.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, torch_dtype=torch.bfloat16).cuda()
    model.config.pad_token_id = pad
    model.gradient_checkpointing_enable()
    items = [(encode(tok, t), y) for t, y in zip(tr.text, tr.y)]
    print(f"teacher={args.teacher} train={len(items)} positive={tr.y.mean():.3f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(items) + args.batch - 1) // args.batch) // args.accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * max(0.0, 1 - s / max(1, steps)))
    model.train()
    k = 0
    t0 = time.time()
    for ep in range(args.epochs):
        tot = 0.0
        for ids, mask, y in batches(items, args.batch, pad, True, rng):
            out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=y.cuda())
            (out.loss / args.accum).backward()
            tot += out.loss.item()
            k += 1
            if k % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad()
        print(f"epoch={ep} mean_loss={tot / max(1, len(items) / args.batch):.4f}", flush=True)
    print(f"train_seconds={time.time() - t0:.0f}", flush=True)

    model.eval()
    model.gradient_checkpointing_disable()
    for name, path in EVALS.items():
        ev = pd.read_parquet(path)
        eitems = [(encode(tok, t), 0) for t in ev.text]
        probs = []
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            for ids, mask, _ in batches(eitems, 8, pad, False, rng):
                logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits.float()
                probs += torch.softmax(logits, -1)[:, 1].cpu().tolist()
        torch.cuda.synchronize()
        sec = time.time() - t0
        out = f"{args.out_dir}/{name}_pred_{args.teacher}.csv"
        pd.DataFrame({"hadm_id": ev.hadm_id, "prob": probs}).to_csv(out, index=False)
        print(f"eval={name} n={len(probs)} infer_seconds={sec:.1f} notes_per_second={len(probs) / sec:.1f}", flush=True)


if __name__ == "__main__":
    main()
