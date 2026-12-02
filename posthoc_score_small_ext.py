"""사후 분석(2026-11-29) 채점: 재학습한 작은 모델의 MIMIC 잠금 절반(의사 판정)과 한림 외부 코호트(주진단) 성능. 집계값만 출력한다.

usage: python posthoc_score_small_ext.py --dir data/small_ext
한림 교사(라벨러, 같은 질문, 단일 에이전트) 행도 함께 낸다.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from score_gold import admission_pred, bootstrap_diff, summarise

TEACHERS = ["labeller", "same_question", "single_agent"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    refs = {
        "mimic": pd.read_parquet("data/gold_locked/gold_locked_labels.parquet").set_index("hadm_id").label_binary.eq("Infection"),
        "hallym": pd.read_parquet("data/hallym_nonicu/reference.parquet").set_index("hadm_id").dx_class.eq("infectious"),
    }
    for cohort, truth in refs.items():
        y = truth.values
        preds, rows = {}, []
        for t in TEACHERS:
            p = pd.read_csv(f"{args.dir}/{cohort}_pred_{t}.csv").set_index("hadm_id").prob.reindex(truth.index)
            preds[f"student_{t}"] = (p >= 0.5).values
            rows.append({"model": f"student_{t}", **summarise(y, preds[f"student_{t}"]), "AUROC": roc_auc_score(y, p.values)})
        if cohort == "hallym":
            cmp = "data/hallym_nonicu/cmp"
            teach = {"labeller": (f"{cmp}/s6v2.jsonl", lambda r: r["s6v2"]["attributed"] == "infection"),
                     "same_question": (f"{cmp}/direct_admission.jsonl", lambda r: r["direct_admission"]["attributed"] == "infection"),
                     "single_agent": (f"{cmp}/direct.jsonl", lambda r: admission_pred(r, "inferable_cause"))}
            for t, (f, fn) in teach.items():
                try:
                    recs = {r["hadm_id"]: r for r in map(json.loads, open(f))}
                except FileNotFoundError:
                    print(f"missing {f}")
                    continue
                p = np.array(["error" not in recs.get(h, {"error": 1}) and fn(recs[h]) for h in truth.index])
                preds[f"teacher_{t}"] = p
                rows.append({"model": f"teacher_{t}", **summarise(y, p)})
        print(f"\n=== {cohort}: n={len(y)} positive={y.sum()} ({y.mean():.3f})")
        print(pd.DataFrame(rows).set_index("model").round(3).to_string())
        sp = {k: v for k, v in preds.items() if k.startswith("student_")}
        print("paired bootstrap (2000, seed 0), labeller-trained student minus other student")
        print(bootstrap_diff(y, sp, "student_labeller").round(3).to_string(index=False))
        if "teacher_labeller" in preds:
            print("labeller-trained student minus teachers")
            print(bootstrap_diff(y, {"student_labeller": preds["student_labeller"], **{k: v for k, v in preds.items() if k.startswith("teacher_")}},
                                 "student_labeller").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
