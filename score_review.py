"""심사 대응 실험 채점(09_preregistration_review_ko.md). 집계값만 출력한다.

A  실제 노트 장기 단위: 의사가 기록한 감염원·대안 진단에 대응한 장기(보류 절반)에서 추론 가능 원인 방향의 균형 정확도(주),
   정형 SOFA와의 부전 일치, 장기에 맞는 검체의 양성 배양 OR(보류 절반 + 쌍 편집 원문)
B  장기 단위 결합만으로 만든 입원 귀속: 라벨러와 비교 방법을 같은 규칙으로(외부, MIMIC 보류 절반)
C1 합성 시험 표본을 독립 판독기 라벨로 다시 채점, 설계–판독기 일치
C2 변형 노트(대명사, 명사구, 완곡, 부정)
D  쌍 편집: 모든 방법이 명시·완곡으로 본 공통 장기, 판독기가 찾은 문장을 지운 중립 편집, 삭제 전 정확도
E  재실행 재현성

usage: python score_review.py --part A|B|C1|C2|D|E
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from score_gold import admission_pred, summarise

ORGANS = ["cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological"]
METHODS = ["ours_full", "direct", "self_reflect", "direct_think", "multi_agent_v1", "ayoub_v1", "clear_v1"]
COMPS = METHODS[1:]
STATED = ("explicit", "hedged")
READ_CAUSE = {"infection": "infection", "non_infectious": "alternative", "both": "multiple", "none": "not_stated"}
R = Path("data/review")
RNG = np.random.default_rng(0)


def load(f):
    return {r["hadm_id"]: r for r in map(json.loads, open(f))} if Path(f).exists() else {}


def organ(rec, o):
    if not rec or "error" in rec:
        return {"acute": False, "status": "missed", "doc": "missed", "inf": "missed"}
    v = rec["organs"][o]
    a = v["dysfunction"] == "acute"
    return {"acute": a, "status": v["status"] if a else "missed", "doc": v["documented_cause"] if a else "missed",
            "inf": v["inferable_cause"] if a else "missed"}


def boot_diff(units, f, n=2000):
    """units: 단위(입원·사례) 목록, f(index 배열) -> 방법별 값 dict. 라벨러 빼기 비교 방법의 차이와 95% 구간."""
    idx = np.arange(len(units))
    base = f(idx)
    bs = [f(RNG.integers(0, len(idx), len(idx))) for _ in range(n)]
    out = {}
    for m in base:
        d = np.array([b["ours_full"] - b[m] for b in bs])
        out[m] = (base[m], base["ours_full"] - base[m], np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5))
    return out


def show(res, label):
    print(f"\n## {label}")
    print(pd.DataFrame(res, index=["value", "ours_minus", "lo", "hi"]).T.round(3).to_string())


def part_a():
    ref = pd.read_parquet(R / "ref_mimic.parquet").set_index("hadm_id")
    out = {m: {**load(f"data/gold_locked/cmp/{m}.jsonl"), **load(f"data/edits/cmp_orig/{m}.jsonl")} for m in METHODS}
    gold = ref[ref.physician != "none"]
    for sofa_filter in (True, False):
        pairs = []
        for h, r in gold.iterrows():
            for o in ORGANS:
                exp = "infection" if r.physician == "infection" and r[f"src_{o}"] else \
                      "alternative" if r.physician == "non_infectious" and r[f"alt_{o}"] else None
                if exp and (r[f"sofa2_{o}"] or not sofa_filter):
                    pairs.append((h, o, exp))
        p = pd.DataFrame(pairs, columns=["hadm_id", "organ", "exp"])
        for m in METHODS:
            pred = [organ(out[m].get(h), o)["inf"] for h, o in zip(p.hadm_id, p.organ)]
            p[m] = [(e == "infection" and x in ("infection", "multiple")) or (e == "alternative" and x == "alternative")
                    for e, x in zip(p.exp, pred)]
        adm = p.hadm_id.unique()
        groups = {h: g for h, g in p.groupby("hadm_id")}

        def bal(ix):
            s = pd.concat([groups[adm[i]] for i in ix])
            return {m: 0.5 * (s[s.exp == "infection"][m].mean() + s[s.exp == "alternative"][m].mean()) for m in METHODS}
        print(f"\nA1 pairs={len(p)} (infection {int((p.exp == 'infection').sum())}, alternative {int((p.exp == 'alternative').sum())}) "
              f"admissions={len(adm)} sofa_filter={sofa_filter}")
        print(p.groupby("exp")[METHODS].mean().round(3).to_string())
        show(boot_diff(adm, bal), f"A1 balanced accuracy of inferable-cause direction (sofa_filter={sofa_filter})")

    adm = ref.index.values
    rows = []
    for m in METHODS:
        k = [cohen_kappa_score(ref[f"sofa2_{o}"], [organ(out[m].get(h), o)["acute"] for h in ref.index]) for o in ORGANS]
        rows.append({"method": m, **{o[:5]: v for o, v in zip(ORGANS, k)}, "mean": np.mean(k)})
    print("\nA2 acute dysfunction vs structured SOFA>=2 (kappa)\n" + pd.DataFrame(rows).set_index("method").round(3).to_string())
    cult_organs = [o for o in ORGANS if o != "neurological"]
    long = []
    for m in METHODS:
        for h in adm:
            for o in cult_organs:
                x = organ(out[m].get(h), o)["inf"]
                if x in ("infection", "multiple", "alternative"):
                    long.append((m, h, o, x != "alternative", bool(ref.loc[h, f"cult_{o}"])))
    L = pd.DataFrame(long, columns=["m", "h", "o", "x", "y"])

    def mh(d):
        num = den = 0.0
        for _, g in d.groupby("o"):
            n = len(g)
            a = (g.x & g.y).sum(); b = (g.x & ~g.y).sum(); c = (~g.x & g.y).sum(); dd = (~g.x & ~g.y).sum()
            num += a * dd / n; den += b * c / n
        return num / den if den > 0 else np.nan
    by = {m: {h: g for h, g in L[L.m == m].groupby("h")} for m in METHODS}

    def ors(ix):
        res = {}
        for m in METHODS:
            parts = [by[m][adm[i]] for i in ix if adm[i] in by[m]]
            res[m] = np.log(mh(pd.concat(parts))) if parts else np.nan
        return res
    r = boot_diff(adm, ors, n=1000)
    print("\nA3 matched-site positive culture, Mantel-Haenszel OR over organs (infection vs alternative label)")
    print(pd.DataFrame({m: {"n_labelled": int((L.m == m).sum()), "OR": np.exp(v[0]),
                            "logOR_ours_minus": v[1], "lo": v[2], "hi": v[3]} for m, v in r.items()}).T.round(3).to_string())


def part_b():
    for name, truth, d in [("external", "data/hallym_nonicu/reference.parquet", "data/hallym_nonicu/cmp"),
                           ("MIMIC held-out", "data/gold_locked/gold_locked_labels.parquet", "data/gold_locked/cmp")]:
        g = pd.read_parquet(truth).set_index("hadm_id")
        y = (g.label_binary.eq("Infection") if "label_binary" in g else g.dx_class.eq("infectious")).values
        preds = {m: np.array([admission_pred(load(f"{d}/{m}.jsonl").get(h, {"error": 1}), "inferable_cause") for h in g.index])
                 for m in METHODS}

        def kap(ix):
            return {m: summarise(y[ix], preds[m][ix])["kappa"] for m in METHODS}
        show(boot_diff(g.index.values, kap), f"B organ-level aggregation only, {name} (kappa)")


def read_doc(v):
    if v["acute"] != "yes":
        return "not_acute"
    return READ_CAUSE[v["cause"]] if v["status"] in STATED else "not_stated"


def part_c1():
    cases = {c["case_id"]: c for c in map(json.loads, open("data/synth_test/cases.jsonl"))}
    rd = {r["hadm_id"]: r["read"] for r in map(json.loads, open(R / "read_synth.jsonl")) if "error" not in r}
    out = {m: load(f"data/synth_test/cmp/{m}.jsonl") for m in METHODS}
    rows = []
    for cid, c in cases.items():
        if cid not in rd:
            continue
        for o in ORGANS:
            rows.append({"case": cid, "organ": o, "plan_inv": c["organs"][o]["level"] != "not_applicable",
                         "plan_doc": c["organs"][o]["truth_documented"], "read": read_doc(rd[cid][o]),
                         **{m: organ(out[m].get(cid), o)["doc"] for m in METHODS}})
    d = pd.DataFrame(rows)
    inv = d[d.plan_inv]
    print(f"\nC1 cases read={d.case.nunique()} of {len(cases)}; reader acute among plan-involved={(inv.read != 'not_acute').mean():.3f}, "
          f"among uninvolved={(d[~d.plan_inv].read != 'not_acute').mean():.3f}")
    both = inv[inv.read != "not_acute"]
    print(f"plan vs reader documented cause (plan-involved, reader acute, n={len(both)}): "
          f"kappa={cohen_kappa_score(both.plan_doc, both.read):.3f} agreement={(both.plan_doc == both.read).mean():.3f}")
    print(pd.crosstab(both.plan_doc, both.read).to_string())
    for name, sub in [("reader labels, reader-acute organs", d[d.read != "not_acute"]),
                      ("plan = reader organs", both[both.plan_doc == both.read])]:
        labs = sorted(set(sub.read))
        cs = sub.case.unique()
        grp = {c: g for c, g in sub.groupby("case")}

        def f1(ix):
            s = pd.concat([grp[cs[i]] for i in ix])
            return {m: f1_score(s.read, s[m], labels=labs, average="macro", zero_division=0) for m in METHODS}
        show(boot_diff(cs, f1, n=1000), f"C1 documented-cause macro-F1 against {name} (n organs={len(sub)})")
        bs = []
        for _ in range(1000):
            ix = RNG.integers(0, len(cs), len(cs))
            v = f1(ix)
            bs.append({m: v["ours_full"] - v[m] for m in COMPS})
        raw = {m: min(1.0, 2 * min(np.mean([b[m] <= 0 for b in bs]), np.mean([b[m] >= 0 for b in bs]))) for m in COMPS}
        order = sorted(raw, key=raw.get)
        holm, run = {}, 0.0
        for i, m in enumerate(order):
            run = max(run, min(1.0, (len(order) - i) * raw[m]))
            holm[m] = run
        print("Holm-adjusted P (ours minus comparator):", {m: round(v, 4) for m, v in holm.items()})


def part_c2():
    meta = pd.read_csv(R / "challenge_meta.csv")
    ver = {r["hadm_id"]: r["read"] for r in map(json.loads, open(R / "verify.jsonl")) if "error" not in r}
    out = {m: load(f"{R}/cmp_challenge/{m}.jsonl") for m in METHODS}
    want = {"infection": "infection", "alternative": "non_infectious"}

    def verified(r):
        v = ver.get(r.hadm_id, {}).get(r.organ)
        if v is None or v["acute"] != "yes":
            return False
        hit = v["cause"] == want[r.planted]
        return {"explicit": v["status"] == "explicit" and hit, "hedged": v["status"] == "hedged" and hit,
                "withdrawn": not (v["status"] in STATED and hit)}[r.expect]
    meta["verified"] = [verified(r) for r in meta.itertuples()]
    print(f"\nC2 variant notes={len(meta)} verified={int(meta.verified.sum())} by variant:",
          meta.groupby("variant").verified.agg(["size", "sum"]).to_dict("index"))
    v = meta[meta.verified].copy()
    for m in METHODS:
        o = [organ(out[m].get(r.hadm_id), r.organ) for r in v.itertuples()]
        v[m] = [{"explicit": x["status"] == "explicit" and x["doc"] == r.planted,
                 "hedged": x["status"] == "hedged" and x["doc"] == r.planted,
                 "withdrawn": not (x["status"] in STATED and x["doc"] == r.planted)}[r.expect] for x, r in zip(o, v.itertuples())]
        v[m + "_lenient"] = [x["status"] in STATED and x["doc"] == r.planted if r.expect != "withdrawn" else None
                             for x, r in zip(o, v.itertuples())]
    for var, g in v.groupby("variant"):
        cs = g.case_id.values

        def acc(ix):
            s = g.iloc[ix]
            return {m: s[m].mean() for m in METHODS}
        show(boot_diff(cs, acc, n=1000), f"C2 {var}: share labelled as expected (n={len(g)})")
        if var == "hedged":
            print("lenient (explicit or hedged, planted cause):", {m: round(g[m + "_lenient"].mean(), 3) for m in METHODS})


def moved_table(edits, odir, edir, common):
    m = edits
    A = {k: load(f"{odir}/{k}.jsonl") for k in METHODS}
    B = {k: load(f"{edir}/{k}.jsonl") for k in METHODS}
    st = lambda rec, o: organ(rec, o)["status"]  # noqa: E731
    elig = {k: [st(A[k].get(h), o) in STATED for h, o in zip(m.hadm_id, m.organ)] for k in METHODS}
    moved = {k: [st(B[k].get(h), o) not in STATED for h, o in zip(m.hadm_id, m.organ)] for k in METHODS}
    e = pd.DataFrame(elig); mv = pd.DataFrame(moved)
    rows = {k: {"eligible": int(e[k].sum()), "moved": mv[k][e[k]].mean()} for k in METHODS}
    print(pd.DataFrame(rows).T.round(3).to_string())
    if common:
        allm = e.all(axis=1).values
        ix0 = np.where(allm)[0]
        print(f"common set (all methods explicit or hedged before deletion): n={len(ix0)}")
        if len(ix0):
            def f(ix):
                return {k: mv[k].values[ix0[ix]].mean() for k in METHODS}
            show(boot_diff(ix0, f, n=2000), "moved on the common set")
        both = {k: (e["ours_full"] & e[k]).values for k in COMPS}
        print("pairwise common sets (labeller and comparator both eligible):")
        print(pd.DataFrame({k: {"n": int(both[k].sum()), "ours": mv["ours_full"][both[k]].mean(), "comp": mv[k][both[k]].mean()}
                            for k in COMPS}).T.round(3).to_string())
    return e


def part_d():
    print("\nD1 original paired edits (vocabulary deletion)")
    e = pd.read_csv("data/edits/edits.csv")
    moved_table(e, "data/edits/cmp_orig", "data/edits/cmp_edit", True)
    print("\nD2 neutral edits (sentences located by the independent reader)")
    n = pd.read_csv(R / "neutral_edits.csv")
    print(f"pairs={len(n)} deleted sentences per note={n.deleted.describe().round(2).to_dict()}")
    moved_table(n, "data/edits/cmp_orig", R / "cmp_neutral", True)
    print("\nD3 pre-deletion labels against the reader (target organ of the 200 original notes)")
    rd = {r["hadm_id"]: r["read"] for r in map(json.loads, open(R / "read_edits.jsonl")) if "error" not in r}
    t = pd.read_csv("data/edits/edits.csv")
    t = t[t.hadm_id.isin(rd)]
    ref = np.array([rd[h][o]["acute"] == "yes" and rd[h][o]["status"] in STATED for h, o in zip(t.hadm_id, t.organ)])
    rows = {}
    for k in METHODS:
        A = load(f"data/edits/cmp_orig/{k}.jsonl")
        p = np.array([organ(A.get(h), o)["status"] in STATED for h, o in zip(t.hadm_id, t.organ)])
        rows[k] = {"labelled_stated": int(p.sum()), "precision": (p & ref).sum() / max(p.sum(), 1),
                   "recall": (p & ref).sum() / max(ref.sum(), 1), "kappa": cohen_kappa_score(ref, p)}
    print(f"reader: stated cause for the target organ in {int(ref.sum())} of {len(t)} notes")
    print(pd.DataFrame(rows).T.round(3).to_string())


def part_e():
    for f, field in [("ours_full", None), ("s6v2", "attributed")]:
        a = load(f"data/gold_locked/{'cmp/ours_full' if f == 'ours_full' else 'cmp_v2/s6v2'}.jsonl")
        b = load(f"{R}/repro/{f}.jsonl")
        hs = [h for h in a if h in b and "error" not in a[h] and "error" not in b[h]]
        if field is None:
            for key in ("dysfunction", "status", "documented_cause", "inferable_cause"):
                agree = np.mean([a[h]["organs"][o][key] == b[h]["organs"][o][key] for h in hs for o in ORGANS])
                print(f"E ours_full {key}: organ-level agreement={agree:.4f} (admissions={len(hs)})")
        else:
            x = [a[h]["s6v2"][field] for h in hs]
            y = [b[h]["s6v2"][field] for h in hs]
            print(f"E s6v2 {field}: agreement={np.mean([i == j for i, j in zip(x, y)]):.4f} kappa={cohen_kappa_score(x, y):.3f} (n={len(hs)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["A", "B", "C1", "C2", "D", "E"])
    args = ap.parse_args()
    {"A": part_a, "B": part_b, "C1": part_c1, "C2": part_c2, "D": part_d, "E": part_e}[args.part]()


if __name__ == "__main__":
    main()
