"""사후 분석(2026-11-30): MIMIC 3,000건과 외부 중환자실 1,550건(개발 자료)을 섞어 작은 모델을 학습한다.

select: 중환자실 노트를 seed 0으로 80/20 나눠, MIMIC + 80%로 학습하고 epoch마다 남은 20%에서 교사 라벨과의 κ를 출력한다(시험 코호트는 쓰지 않는다).
final:  MIMIC + 중환자실 전체로 학습하고 --stop-epoch에서 멈춰 MIMIC 보류 절반과 외부 비중환자실 코호트를 예측한다.
교사 라벨은 같은 교사로 두 자료 모두 만든 것을 쓴다. 집계값만 출력한다.
"""
import argparse
import json
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_small import batches, encode, teacher_label

EVALS = {"mimic": "data/gold_locked/gold_locked_notes.parquet", "hallym": "data/hallym_nonicu/notes.parquet"}


def labelled(path, labels, teacher):
    recs = {r["hadm_id"]: r for r in map(json.loads, open(labels))}
    d = pd.read_parquet(path)[["hadm_id", "text"]]
    return d.assign(y=[teacher_label(teacher, recs[h]) if h in recs else None for h in d.hadm_id]).dropna(subset=["y"])


def predict(model, tok, pad, texts, rng):
    items = [(encode(tok, t), 0) for t in texts]
    probs = []
    model.eval()
    with torch.no_grad():
        for ids, mask, _ in batches(items, 8, pad, False, rng):
            probs += torch.softmax(model(input_ids=ids.cuda(), attention_mask=mask.cuda()).logits.float(), -1)[:, 1].cpu().tolist()
    model.train()
    return np.array(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["select", "final"], required=True)
    ap.add_argument("--teacher", required=True, choices=["labeller", "same_question", "single_agent"])
    ap.add_argument("--labels-mimic", required=True)
    ap.add_argument("--labels-icu", required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--stop-epoch", type=int, default=3)
    ap.add_argument("--out-dir", default="data/small_mix")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B-Base")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    mim = labelled("data/mimic_pool/small_train.parquet", args.labels_mimic, args.teacher)
    icu = labelled("data/hallym/hallym_notes.parquet", args.labels_icu, args.teacher)
    dev = None
    if args.mode == "select":
        perm = np.random.default_rng(0).permutation(len(icu))
        cut = int(0.8 * len(icu))
        dev, icu = icu.iloc[perm[cut:]], icu.iloc[perm[:cut]]
    tr = pd.concat([mim, icu])
    tok = AutoTokenizer.from_pretrained(args.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2, torch_dtype=torch.bfloat16).cuda()
    model.config.pad_token_id = pad
    model.gradient_checkpointing_enable()
    items = [(encode(tok, t), y) for t, y in zip(tr.text, tr.y)]
    print(f"mode={args.mode} teacher={args.teacher} lr={args.lr} train={len(items)} (mimic {len(mim)}, icu {len(icu)}) positive={tr.y.mean():.3f}", flush=True)
    batch, accum = 4, 4
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(items) + batch - 1) // batch) // accum
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, steps // 10)) * max(0.0, 1 - s / max(1, steps)))
    model.train()
    k = 0
    for ep in range(1, args.stop_epoch + 1):
        for ids, mask, y in batches(items, batch, pad, True, rng):
            out = model(input_ids=ids.cuda(), attention_mask=mask.cuda(), labels=y.cuda())
            (out.loss / accum).backward()
            k += 1
            if k % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step(), opt.zero_grad()
        if dev is not None:
            p = predict(model, tok, pad, dev.text, rng)
            y = dev.y.astype(bool).values
            print(f"SELECT lr={args.lr} epoch={ep} dev_n={len(dev)} kappa_vs_teacher={cohen_kappa_score(y, p >= 0.5):.3f} pred_pos={(p >= 0.5).mean():.3f}", flush=True)
    if args.mode == "final":
        for name, path in EVALS.items():
            ev = pd.read_parquet(path)
            p = predict(model, tok, pad, ev.text, rng)
            pd.DataFrame({"hadm_id": ev.hadm_id, "prob": p}).to_csv(f"{args.out_dir}/{name}_pred_{args.teacher}.csv", index=False)
            print(f"FINAL eval={name} n={len(p)}", flush=True)


if __name__ == "__main__":
    main()
