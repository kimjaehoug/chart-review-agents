"""백본 비교 집계(08_preregistration_backbone_ko.md). 백본별 출력 폴더를 읽어 방법별 κ·F1과 실패율을 한 표로 모으고,
백본 간 범위(최대 − 최소)와 표준편차를 낸다. 집계값만 출력한다.

usage: python score_backbone.py --truth data/hallym_nonicu/reference.parquet --dirs qwen36=data/hallym_nonicu/cmp q38=data/bb/q38/hallym ...
방법: ours_v2(s6v2 attributed), direct_admission, 장기 출력 비교 방법(추론 가능 기준으로 입원 단위 묶음).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_gold import admission_pred, summarise

COMPARATORS = ["direct", "self_reflect", "multi_agent_v1"]


def load(f):
    return {r["hadm_id"]: r for r in map(json.loads, open(f))} if f.exists() else None


def ok(recs, h):
    return h in recs and "error" not in recs[h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--dirs", nargs="+", required=True, help="이름=폴더")
    args = ap.parse_args()
    g = pd.read_parquet(args.truth).set_index("hadm_id")
    y = (g.label_binary.eq("Infection") if "label_binary" in g else g.dx_class.eq("infectious")).values
    rows = []
    for spec in args.dirs:
        bb, d = spec.split("=", 1)
        d = Path(d)
        v2, da = load(d / "s6v2.jsonl"), load(d / "direct_admission.jsonl")
        preds = {}
        if v2:
            preds["ours_v2"] = ([ok(v2, h) and v2[h]["s6v2"]["attributed"] == "infection" for h in g.index], v2)
        if da:
            preds["direct_admission"] = ([ok(da, h) and da[h]["direct_admission"]["attributed"] == "infection" for h in g.index], da)
        for m in COMPARATORS:
            recs = load(d / f"{m}.jsonl")
            if recs:
                preds[m] = ([admission_pred(recs.get(h, {"error": 1}), "inferable_cause") for h in g.index], recs)
        for m, (p, recs) in preds.items():
            s = summarise(y, np.array(p))
            rows.append({"backbone": bb, "method": m, "kappa": s["kappa"], "F1": s["F1"], "spec": s["spec"],
                         "fail_rate": np.mean([not ok(recs, h) for h in g.index])})
    t = pd.DataFrame(rows)
    print(f"admissions={len(g)} positive={y.sum()}")
    for k in ("kappa", "F1", "fail_rate"):
        print(f"\n## {k}")
        w = t.pivot(index="method", columns="backbone", values=k)
        if k != "fail_rate":
            w = w.assign(range=w.max(axis=1) - w.min(axis=1), sd=w.std(axis=1))
        print(w.round(3).to_string())


if __name__ == "__main__":
    main()
