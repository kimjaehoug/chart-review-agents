"""사후 분석(2026-12-02): 합성 시험 표본을 독립 판독기 라벨로 다시 채점한 결과(score_review.py C1)를 원본 계획 단위로 재표집한다.
집계값만 출력한다. 원본과 짝 노트를 한 묶음으로 뽑고(부트스트랩 2,000회, seed 0), 양측 P는 (k+1)/(B+1), 비교 방법 안에서 Holm.

usage: python posthoc_reader_cluster.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import score_v3  # noqa: F401  라벨러 출력 경로를 최종 설정으로 바꾼다
import score_review as sr


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def main(n_boot=2000):
    cases = {c["case_id"]: c for c in map(json.loads, open("data/synth_test/cases.jsonl"))}
    plan = {cid: (c["pair_of"] or cid) for cid, c in cases.items()}
    rd = {r["hadm_id"]: r["read"] for r in map(json.loads, open(sr.R / "read_synth.jsonl")) if "error" not in r}
    out = {m: sr.load(f"data/synth_test/cmp/{m}.jsonl") for m in sr.METHODS}
    rows = []
    for cid, c in cases.items():
        if cid not in rd:
            continue
        for o in sr.ORGANS:
            rows.append({"case": cid, "plan": plan[cid], "plan_inv": c["organs"][o]["level"] != "not_applicable",
                         "plan_doc": c["organs"][o]["truth_documented"], "read": sr.read_doc(rd[cid][o]),
                         **{m: sr.organ(out[m].get(cid), o)["doc"] for m in sr.METHODS}})
    d = pd.DataFrame(rows)
    inv = d[d.plan_inv]
    both = inv[inv.read != "not_acute"]
    rng = np.random.default_rng(0)
    for name, sub in [("reader labels, reader-acute organs", d[d.read != "not_acute"]),
                      ("plan = reader organs", both[both.plan_doc == both.read])]:
        labs = sorted(set(sub.read))
        plans = sub.plan.unique()
        grp = {p: g for p, g in sub.groupby("plan")}
        f1 = lambda s: {m: f1_score(s.read, s[m], labels=labs, average="macro", zero_division=0) for m in sr.METHODS}
        base = f1(sub)
        bs = [f1(pd.concat([grp[plans[i]] for i in rng.integers(0, len(plans), len(plans))])) for _ in range(n_boot)]
        res = []
        for m in sr.COMPS:
            dd = np.array([b["ours_full"] - b[m] for b in bs])
            res.append({"method": m, "value": base[m], "diff": base["ours_full"] - base[m],
                        "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5),
                        "p": min(1.0, 2 * min((dd <= 0).sum() + 1, (dd >= 0).sum() + 1) / (n_boot + 1))})
        t = pd.DataFrame(res).set_index("method")
        t["p_holm"] = holm(t.p.values)
        print(f"\n## {name}: organs={len(sub)} plans={len(plans)} labeller={base['ours_full']:.3f}")
        print(t.round(4).to_string())


if __name__ == "__main__":
    main()
