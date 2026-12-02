"""S6 v2 평가 채점(06_preregistration_v2_ko.md). 집계값만 출력한다(노트 원문 출력 없음).

usage: python score_v2.py --truth data/hallym_nonicu/reference.parquet --dir data/hallym_nonicu/cmp
정답: label_binary가 있으면 의사 판정(Infection), 없으면 dx_class(infectious).
주 방법 ours_v2 = S6 v2 attributed(s6v2.jsonl). 보조 ours_v2_principal = S6 v2 principal, ours_v1 = ours_full+S6.
비교 방법(장기 출력)은 입원 단위로 묶어 추론 가능 기준(주)과 기록 기준으로 채점하고, direct_admission은 그 출력 그대로 쓴다.
실행 실패는 감염 아님으로 센다.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from score_gold import admission_pred, bootstrap_diff, summarise
from score_hallym import STRUCTURED

OURS = {"s6v2", "direct_admission", "ours_full"}


def load(f):
    return {r["hadm_id"]: r for r in map(json.loads, open(f))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref", default="ours_v2")
    args = ap.parse_args()
    g = pd.read_parquet(args.truth).set_index("hadm_id")
    y = (g.label_binary.eq("Infection") if "label_binary" in g else g.dx_class.eq("infectious")).values
    print(f"admissions={len(g)} positive={y.sum()} ({y.mean():.3f})")
    d = Path(args.dir)
    preds, errors = {}, {}

    def ok(recs, h):
        return h in recs and "error" not in recs[h]
    v2 = load(d / "s6v2.jsonl")
    for name, key in (("ours_v2", "attributed"), ("ours_v2_principal", "principal")):
        preds[name] = np.array([ok(v2, h) and v2[h]["s6v2"][key] == "infection" for h in g.index])
        errors[name] = sum(not ok(v2, h) for h in g.index)
    da = load(d / "direct_admission.jsonl")
    preds["direct_admission"] = np.array([ok(da, h) and da[h]["direct_admission"]["attributed"] == "infection" for h in g.index])
    errors["direct_admission"] = sum(not ok(da, h) for h in g.index)
    organ_rows = []
    for f in sorted(d.glob("*.jsonl")):
        if f.stem in OURS - {"ours_full"}:
            continue
        recs = load(f)
        missing = {"error": "missing"}
        if f.stem == "ours_full":
            preds["ours_v1"] = np.array([admission_pred(recs.get(h, missing), "inferable_cause", True) for h in g.index])
            errors["ours_v1"] = sum(not ok(recs, h) for h in g.index)
        else:
            for field, tag in (("inferable_cause", ""), ("documented_cause", "_doc")):
                preds[f.stem + tag] = np.array([admission_pred(recs.get(h, missing), field) for h in g.index])
                errors[f.stem + tag] = sum(not ok(recs, h) for h in g.index)
        if not {"vasopressor_ever", "o2_therapy_method", "rrt_use", "admission_confusion"} <= set(g.columns):
            continue
        for organ, rule in STRUCTURED.items():
            t = np.array([rule(r) for r in g.itertuples()])
            p = np.array([ok(recs, h) and recs[h]["organs"][organ]["dysfunction"] == "acute" for h in g.index])
            organ_rows.append({"method": f.stem, "organ": organ, "prevalence": t.mean(), "sens": (t & p).sum() / max(t.sum(), 1),
                               "spec": (~t & ~p).sum() / max((~t).sum(), 1), "kappa": cohen_kappa_score(t, p)})
    table = pd.DataFrame({m: summarise(y, p) | {"errors": errors[m]} for m, p in preds.items()}).T
    print(table[["errors", "kappa", "F1", "sens", "spec", "pred_pos", "acc"]].astype(float).round(3).to_string())
    print(f"\npaired bootstrap (2000, seed 0), {args.ref} minus comparator")
    print(bootstrap_diff(y, preds, args.ref).round(3).to_string(index=False))
    if organ_rows:
        print("\norgan dysfunction vs structured records (secondary)")
        print(pd.DataFrame(organ_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
