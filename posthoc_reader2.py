"""사후 분석(2026-12-02, 두 번째 판독기를 돌리기 전에 고정): 실제 노트 장기 단위 판독(09 D3)의 판독기 신뢰도.

대상: 쌍 편집 원문 200건의 대상 장기(edits.csv). 판독기 1 = gpt-oss-120b(사전에 정한 D3, read_edits.jsonl),
판독기 2 = Gemma-4-31B-it(같은 reader.py, 같은 지시문, read_edits_gemma.jsonl).
참조: 판독기가 급성이고 원인을 명시·완곡으로 기록했다고 읽은 경우 '진술됨'.
- 판독기 간 일치: 진술됨 여부의 κ와 일치율, 둘 다 진술됨인 장기에서 원인 유형 일치율.
- 방법별(라벨러 최종 출력, 비교 방법 6개): 명시·완곡 라벨의 정밀도, 재현율, κ를 판독기 1, 판독기 2, 두 판독기 합의
  (두 판독기가 같은 판단을 한 장기만)에 대해.
- 정밀도 차이(라벨러 빼기 비교 방법): 노트 단위 부트스트랩 2,000회(seed 0), 양측 P = (k+1)/(B+1), 비교 방법 안 Holm.
집계값만 출력한다.

usage: python posthoc_reader2.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import score_v3  # noqa: F401  라벨러 출력 경로를 최종 설정으로 바꾼다
import score_review as sr

READ_CAUSE = {"infection": "infection", "non_infectious": "alternative", "both": "multiple"}


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def reads(path):
    return {r["hadm_id"]: r["read"] for r in map(json.loads, open(path)) if "error" not in r}


def main(n_boot=2000):
    r1, r2 = reads(sr.R / "read_edits.jsonl"), reads(sr.R / "read_edits_gemma.jsonl")
    t = pd.read_csv("data/edits/edits.csv")
    t = t[t.hadm_id.isin(r1) & t.hadm_id.isin(r2)].reset_index(drop=True)
    st = lambda rd, h, o: rd[h][o]["acute"] == "yes" and rd[h][o]["status"] in sr.STATED
    t["r1"] = [st(r1, h, o) for h, o in zip(t.hadm_id, t.organ)]
    t["r2"] = [st(r2, h, o) for h, o in zip(t.hadm_id, t.organ)]
    both = t.r1 & t.r2
    c1 = [READ_CAUSE.get(r1[h][o]["cause"]) for h, o in zip(t.hadm_id[both], t.organ[both])]
    c2 = [READ_CAUSE.get(r2[h][o]["cause"]) for h, o in zip(t.hadm_id[both], t.organ[both])]
    print(f"notes read by both={len(t)}; stated: reader1={int(t.r1.sum())} reader2={int(t.r2.sum())} both={int(both.sum())}")
    print(f"inter-reader agreement on stated: {np.mean(t.r1 == t.r2):.3f}, kappa {cohen_kappa_score(t.r1, t.r2):.3f}; "
          f"cause type agreement where both stated: {np.mean([a == b for a, b in zip(c1, c2)]):.3f}")
    for m in sr.METHODS:
        A = sr.load(f"data/edits/cmp_orig/{m}.jsonl")
        t[m] = [sr.organ(A.get(h), o)["status"] in sr.STATED for h, o in zip(t.hadm_id, t.organ)]
    agree = t[t.r1 == t.r2].reset_index(drop=True)
    agree["cons"] = agree.r1
    rng = np.random.default_rng(0)
    for name, d, ref in [("reader 1 (gpt-oss-120b)", t, "r1"), ("reader 2 (Gemma-4-31B-it)", t, "r2"), ("consensus (readers agree)", agree, "cons")]:
        def metr(x, m):
            p, y = x[m].values, x[ref].values
            return {"labelled": int(p.sum()), "precision": (p & y).sum() / max(p.sum(), 1), "recall": (p & y).sum() / max(y.sum(), 1),
                    "kappa": cohen_kappa_score(y, p)}
        tab = pd.DataFrame({m: metr(d, m) for m in sr.METHODS}).T
        draws = [rng.integers(0, len(d), len(d)) for _ in range(n_boot)]
        rows = []
        for m in sr.COMPS:
            dd = np.array([metr(d.iloc[ix], "ours_full")["precision"] - metr(d.iloc[ix], m)["precision"] for ix in draws])
            rows.append({"vs": m, "diff": tab.loc["ours_full", "precision"] - tab.loc[m, "precision"],
                         "lo": np.percentile(dd, 2.5), "hi": np.percentile(dd, 97.5),
                         "p": min(1.0, 2 * min(np.sum(dd <= 0) + 1, np.sum(dd >= 0) + 1) / (n_boot + 1))})
        r = pd.DataFrame(rows).set_index("vs")
        r["p_holm"] = holm(r.p.values)
        print(f"\n## {name}: organs={len(d)}, stated by reference={int(d[ref].sum())}")
        print(tab.round(3).to_string())
        print("precision, labeller minus comparator")
        print(r.round(3).to_string())


if __name__ == "__main__":
    main()
