"""작은 모델 학습(07_preregistration_final_ko.md): 교사 라벨로 입원 단위 감염 귀속 분류기를 학습하고 의사 판정에 적용한다.

교사 라벨 종류
  labeller          : S6 입원 단위 귀속(s6v2.jsonl의 attributed)
  same_question     : 같은 질문 프롬프트(direct_admission.jsonl)
  single_agent      : 단일 에이전트 장기 출력을 입원 단위로 묶음(direct.jsonl, 추론 가능 기준)
실행 실패 노트는 학습에서 뺀다. 입력은 앞 1,024토큰과 뒤 3,072토큰. 예측 확률을 csv로 남기고 집계만 출력한다.

usage: python train_small.py --teacher labeller --labels data/small/cmp/s6v2.jsonl --train data/small/train_notes.parquet \
           --eval-notes data/gold_locked/gold_locked_notes.parquet --out data/small/pred_labeller.csv
"""
import argparse
import json
import random

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from score_gold import admission_pred

HEAD, TAIL = 1024, 3072


def teacher_label(kind, rec):
    if "error" in rec:
        return None
    if kind == "labeller":
        return rec["s6v2"]["attributed"] == "infection"
    if kind == "same_question":
        return rec["direct_admission"]["attributed"] == "infection"
    return admission_pred(rec, "inferable_cause")


def encode(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) > HEAD + TAIL:
        ids = ids[:HEAD] + ids[-TAIL:]
    return ids


def batches(items, size, pad_id, shuffle, rng):
    order = list(range(len(items)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = [items[j] for j in order[i:i + size]]
        n = max(len(x[0]) for x in chunk)
        ids = torch.full((len(chunk), n), pad_id)
        mask = torch.zeros((len(chunk), n), dtype=torch.long)
        for k, (x, _) in enumerate(chunk):
            ids[k, :len(x)], mask[k, :len(x)] = torch.tensor(x), 1
        yield ids, mask, torch.tensor([int(y) for _, y in chunk])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, choices=["labeller", "same_question", "single_agent"])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval-notes", required=True)
    ap.add_argument("--out", required=True)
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

    model.eval()
    ev = pd.read_parquet(args.eval_notes)
    eitems = [(encode(tok, t), 0) for t in ev.text]
    probs = []
    with torch.no_grad():
        for ids, mask, _ in batches(eitems, 8, pad, False, rng):
            logits = model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits.float()
            probs += torch.softmax(logits, -1)[:, 1].cpu().tolist()
    pd.DataFrame({"hadm_id": ev.hadm_id, "prob": probs}).to_csv(args.out, index=False)
    print(f"wrote {args.out} n={len(probs)}")


if __name__ == "__main__":
    main()
