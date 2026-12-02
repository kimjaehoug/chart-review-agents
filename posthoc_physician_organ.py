"""사후 분석(2026-12-02): 의사 판정 기록에 대응한 장기(사전에 정한 09 A1 / 10 H1과 같은 쌍)에서
최종 라벨러와 비교 방법의 균형 정확도를, 원인을 낸 비율(포괄)과 원인을 냈을 때의 정확도로 나누고 기록 단계별로 본다.
집계값만 출력한다. 구간은 입원 단위 부트스트랩 2,000회(seed 0).

usage: python posthoc_physician_organ.py
"""
import json

import numpy as np
import pandas as pd

from score_review import COMPS, ORGANS, R

TIERS = [("stated", {"explicit", "hedged"}), ("+implied", {"explicit", "hedged", "implied"})]
GIVEN = ("infection", "multiple", "alternative")


def load(f):
    return {r["hadm_id"]: r for r in map(json.loads, open(f))}


def pred(rec, o, tier):
    if not rec or "error" in rec:
        return "missed"
    v = rec["organs"][o]
    if v["dysfunction"] != "acute":
        return "not_acute"
    if tier == "final":  # 사전에 정한 분석과 같은 출력: 라벨러는 귀속 원인, 비교 방법은 추론 가능 원인
        return v.get("attributed_cause", v["inferable_cause"])
    statuses = dict(TIERS)[tier]
    if v["status"] not in statuses:
        return "not_stated"
    return v["documented_cause"] if v["status"] in ("explicit", "hedged") else v["inferable_cause"]


def summarise(p, col):
    given = p[col].isin(GIVEN)
    right = ((p.exp == "infection") & p[col].isin(["infection", "multiple"])) | ((p.exp == "alternative") & (p[col] == "alternative"))
    bal = 0.5 * (right[p.exp == "infection"].mean() + right[p.exp == "alternative"].mean())
    return {"coverage": given.mean(), "precision": right[given].mean() if given.any() else np.nan, "balanced_acc": bal}


def main(n_boot=2000):
    ref = pd.read_parquet(R / "ref_mimic.parquet").set_index("hadm_id")
    gold = ref[ref.physician != "none"]
    recs = {"labeller": load("data/v3/gold_locked/ours_full.jsonl"), **{m: load(f"data/gold_locked/cmp/{m}.jsonl") for m in COMPS}}
    rng = np.random.default_rng(0)
    for sofa_filter in (True, False):
        pairs = [(h, o, "infection" if r.physician == "infection" else "alternative") for h, r in gold.iterrows() for o in ORGANS
                 if (r[f"sofa2_{o}"] or not sofa_filter)
                 and ((r.physician == "infection" and r[f"src_{o}"]) or (r.physician == "non_infectious" and r[f"alt_{o}"]))]
        p = pd.DataFrame(pairs, columns=["hadm_id", "organ", "exp"])
        cols = []
        for m, rr in recs.items():
            for tier in ["stated", "+implied", "final"]:
                c = f"{m}|{tier}"
                p[c] = [pred(rr.get(h), o, tier) for h, o in zip(p.hadm_id, p.organ)]
                cols.append(c)
        adm = p.hadm_id.unique()
        groups = {h: g.index.values for h, g in p.groupby("hadm_id")}
        draws = [np.concatenate([groups[adm[i]] for i in rng.integers(0, len(adm), len(adm))]) for _ in range(n_boot)]
        rows = []
        for c in cols:
            s = summarise(p, c)
            b = pd.DataFrame([summarise(p.loc[ix], c) for ix in draws])
            rows.append({"col": c, **{k: round(v, 3) for k, v in s.items()},
                         "prec_lo": round(np.nanpercentile(b.precision, 2.5), 3), "prec_hi": round(np.nanpercentile(b.precision, 97.5), 3),
                         "bal_lo": round(np.nanpercentile(b.balanced_acc, 2.5), 3), "bal_hi": round(np.nanpercentile(b.balanced_acc, 97.5), 3)})
        # 원인을 냈을 때의 정확도: 라벨러 빼기 비교 방법(최종 출력), 쌍체
        diffs = []
        for m in COMPS:
            d = []
            for ix in draws:
                q = p.loc[ix]
                d.append(summarise(q, "labeller|final")["precision"] - summarise(q, f"{m}|final")["precision"])
            d = np.array(d)
            diffs.append({"vs": m, "prec_diff": round(summarise(p, "labeller|final")["precision"] - summarise(p, f"{m}|final")["precision"], 3),
                          "lo": round(np.nanpercentile(d, 2.5), 3), "hi": round(np.nanpercentile(d, 97.5), 3)})
        print(f"\n## pairs={len(p)} (infection {int((p.exp == 'infection').sum())}, alternative {int((p.exp == 'alternative').sum())}) "
              f"admissions={len(adm)} sofa_filter={sofa_filter}")
        print(pd.DataFrame(rows).set_index("col").to_string())
        print("precision when a cause is given, labeller minus comparator (final outputs)")
        print(pd.DataFrame(diffs).set_index("vs").to_string())


if __name__ == "__main__":
    main()
