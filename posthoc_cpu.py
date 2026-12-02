"""사후 분석(2026-11-30), LLM 없이 저장된 출력만 쓴다. 집계값만 출력한다.

A. 입원 단위 비교의 다중 비교 보정: 라벨러 대 7개 비교 방법 κ 차이의 짝지은 부트스트랩(2,000회, seed 0) 양측 P를 Holm으로 보정.
B. 위험-포괄 범위(risk-coverage): 기록 상태 단계(명시 → 완곡 → 암시 → 귀속)를 넓혀 가며 원인을 낸 장기의 비율과 정밀도.
   B1 합성 시험 표본(계획한 원인), 전체와 충실도 통과. B2 ICD 장기 원인 코드(452 MIMIC 노트, 13A와 같은 참조와 지표).

usage: python posthoc_cpu.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import icd_organ
from score_gold import admission_pred

COMPARATORS = ["direct_admission", "self_reflect", "direct", "ayoub_v1", "multi_agent_v1", "clear_v1", "direct_think"]
ORGAN_METHODS = ["direct", "self_reflect", "direct_think", "multi_agent_v1", "ayoub_v1", "clear_v1"]
TIERS = [("explicit", {"explicit"}), ("+hedged", {"explicit", "hedged"}), ("+implied", {"explicit", "hedged", "implied"})]


def load(f):
    return {r["hadm_id"]: r for r in map(json.loads, open(f))}


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def admission_preds(index, s6_file, da_file, cmp_dir):
    s6, da = load(s6_file), load(da_file)
    ok = lambda recs, h: h in recs and "error" not in recs[h]
    preds = {"labeller": np.array([ok(s6, h) and s6[h]["s6v2"]["attributed"] == "infection" for h in index]),
             "direct_admission": np.array([ok(da, h) and da[h]["direct_admission"]["attributed"] == "infection" for h in index])}
    for m in COMPARATORS[1:]:
        recs = load(Path(cmp_dir) / f"{m}.jsonl")
        preds[m] = np.array([h in recs and admission_pred(recs[h], "inferable_cause") for h in index])
    return preds


def part_a():
    cohorts = {
        "external": (pd.read_parquet("data/hallym_nonicu/reference.parquet").set_index("hadm_id").dx_class.eq("infectious"),
                     "data/hallym_nonicu/cmp/s6v2.jsonl", "data/hallym_nonicu/cmp/direct_admission.jsonl", "data/hallym_nonicu/cmp"),
        "mimic": (pd.read_parquet("data/gold_locked/gold_locked_labels.parquet").set_index("hadm_id").label_binary.eq("Infection"),
                  "data/gold_locked/cmp_v2/s6v2.jsonl", "data/gold_locked/cmp_v2/direct_admission.jsonl", "data/gold_locked/cmp"),
    }
    for name, (truth, s6f, daf, cmp_dir) in cohorts.items():
        y = truth.values
        preds = admission_preds(truth.index, s6f, daf, cmp_dir)
        rng = np.random.default_rng(0)
        idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
        k_ref = [cohen_kappa_score(y[i], preds["labeller"][i]) for i in idx]
        rows = []
        for m in COMPARATORS:
            d = np.array(k_ref) - np.array([cohen_kappa_score(y[i], preds[m][i]) for i in idx])
            rows.append({"vs": m, "kappa_m": cohen_kappa_score(y, preds[m]),
                         "diff": cohen_kappa_score(y, preds["labeller"]) - cohen_kappa_score(y, preds[m]),
                         "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                         "p": min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1))})  # (k+1)/(B+1): 0이 되지 않게
        t = pd.DataFrame(rows)
        t["p_holm"] = holm(t.p.values)
        # Holm 단계 하강에 맞춘 동시 구간: k번째로 작은 P에 alpha/(m-k+1)
        t = t.sort_values("p").reset_index(drop=True)
        m = len(t)
        for k, r in t.iterrows():
            a = 0.05 / (m - k)
            mm = r.vs
            d = np.array(k_ref) - np.array([cohen_kappa_score(y[i], preds[mm][i]) for i in idx])
            t.loc[k, "lo_holm"], t.loc[k, "hi_holm"] = np.percentile(d, 100 * a / 2), np.percentile(d, 100 * (1 - a / 2))
        print(f"\n## A. {name}: n={len(y)} labeller kappa={cohen_kappa_score(y, preds['labeller']):.3f}")
        print(t.round(4).to_string(index=False))


def tier_pred(lab, statuses, field):
    if lab is None or lab["dysfunction"] != "acute":
        return "missed"
    if field == "attributed":
        return lab.get("attributed_cause", lab["inferable_cause"])
    if lab["status"] not in statuses:
        return "missed"
    return lab["documented_cause"] if lab["status"] in ("explicit", "hedged") else lab["inferable_cause"]


def synth_rows(cases, labels, bad):
    out = []
    for cid, c in cases.items():
        lab = labels.get(cid)
        if lab is None:
            continue
        for o, v in c["organs"].items():
            if v["level"] == "not_applicable":
                continue
            p = None if "error" in lab else lab["organs"][o]
            row = {"case_id": cid, "fid": cid not in bad, "true": v["true_cause"], "level": v["level"]}
            for t, s in TIERS:
                row[t] = tier_pred(p, s, "status")
            row["+attributed"] = tier_pred(p, None, "attributed")
            out.append(row)
    return pd.DataFrame(out)


def part_b1():
    cases = {c["case_id"]: c for c in map(json.loads, open("data/synth_test/cases.jsonl"))}
    k = next(iter(cases.values()))
    o = next(v for v in k["organs"].values() if v["level"] != "not_applicable")
    print("\n## B1 organ plan keys:", sorted(o.keys()))
    f = pd.read_csv("data/synth_test/notes_fidelity.csv")
    bad = set(f[f.fail].case_id)
    res = []
    for m in ["ours_full"] + ORGAN_METHODS:
        d = synth_rows(cases, load(f"data/v3/synth_test/{m}.jsonl"), bad)
        for subset, dd in (("all", d), ("fidelity", d[d.fid])):
            for t in [x for x, _ in TIERS] + (["+attributed"] if m == "ours_full" else []):
                given = dd[t].isin(["infection", "alternative", "multiple"])
                res.append({"method": m, "set": subset, "tier": t, "n_organs": len(dd), "coverage": given.mean(),
                            "precision": (dd[t] == dd.true)[given].mean()})
    print(pd.DataFrame(res).round(3).to_string(index=False))


def part_b2():
    ref = icd_organ.reference()
    ref = ref[ref.ref.ne("multiple")].reset_index(drop=True)
    recs = {m: {} for m in icd_organ.METHODS}
    for cmp, v3 in icd_organ.SETS:
        for m in icd_organ.METHODS:
            recs[m].update(icd_organ.load(Path(v3 if m == "ours_full" else cmp) / f"{m}.jsonl"))
    d = ref.copy()
    cols = []
    for m in icd_organ.METHODS:
        labs = [(recs[m].get(h) or {}).get("organs", {}).get(o) if "error" not in (recs[m].get(h) or {}) else None
                for h, o in zip(ref.hadm_id, ref.organ)]
        for t, s in TIERS:
            d[f"{m}|{t}"] = [tier_pred(lab, s, "status") for lab in labs]
            cols.append(f"{m}|{t}")
        if m == "ours_full":
            d[f"{m}|+attributed"] = [tier_pred(lab, None, "attributed") for lab in labs]
            cols.append(f"{m}|+attributed")
    adm = d.hadm_id.unique()
    groups = {h: g.index.values for h, g in d.groupby("hadm_id")}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([groups[adm[i]] for i in rng.integers(0, len(adm), len(adm))]) for _ in range(2000)]
    rows = []
    for c in cols:
        base = icd_organ.metrics(d, c)
        row = {"col": c, **base}
        if c.startswith("ours_full"):
            b = [icd_organ.metrics(d.iloc[ix].reset_index(drop=True), c)["given_bal"] for ix in boots]
            row["lo"], row["hi"] = np.nanpercentile(b, [2.5, 97.5])
        rows.append(row)
    print(f"\n## B2 ICD reference organs={len(d)} admissions={len(adm)}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    part_a()
    part_b1()
    part_b2()
