"""사후 분석(2026-12-02): 합성 시험 표본의 재표집 단위를 원본 계획으로 바꾼다. 집계값만 출력한다.

원본 노트와 그 짝 노트는 같은 계획에서 나왔으므로 한 묶음(원본 계획 300개)으로 함께 뽑는다.
신뢰구간: 묶음 단위 부트스트랩 2,000회(seed 0). 쌍체 차이의 양측 P는 (k+1)/(B+1)로 구해 0이 되지 않게 하고,
비교 방법 묶음과 단계 제거 묶음 안에서 Holm으로 보정한다. Holm 단계 하강에 맞춘 구간(k번째로 작은 P에 alpha/(m-k))도 낸다.
macro-F1은 묶음별 혼동행렬을 더해 계산하므로 score_synth_test.py의 값과 점추정이 같다.

usage: python posthoc_synth_cluster.py --cases data/synth_test/cases.jsonl --dir data/v3/synth_test --fidelity data/synth_test/notes_fidelity.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_synth import rows

REF = "ours_full"
FIELDS = {"documented_F1": ("true_doc", "pred_doc"), "inferable_F1": ("true_inf", "pred_inf"), "status_F1": ("true_status", "pred_status")}


def confusion_by_cluster(d, t, p, clusters, labels):
    """묶음마다 (참, 예측) 혼동행렬을 펴서 쌓는다. 행 = 묶음."""
    inv = d[d.involved]
    li = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    out = np.zeros((len(clusters), k * k))
    ci = {c: i for i, c in enumerate(clusters)}
    for c, tt, pp in zip(inv.cluster, inv[t], inv[p]):
        out[ci[c], li[tt] * k + li[pp]] += 1
    return out


def macro_f1(conf, k, true_idx):
    """conf: (..., k*k). 표본에 나타난 참 라벨에 대한 macro-F1(sklearn labels=sorted(set(true))와 같음)."""
    c = conf.reshape(conf.shape[:-1] + (k, k))
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    row, col = c.sum(-1), c.sum(-2)
    f1 = np.where(2 * tp + (col - tp) + (row - tp) > 0, 2 * tp / np.maximum(2 * tp + (col - tp) + (row - tp), 1e-12), 0.0)
    present = row > 0
    mask = present & np.isin(np.arange(k), true_idx)
    return (f1 * mask).sum(-1) / mask.sum(-1)


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def evaluate(frames, n_boot, seed):
    clusters = sorted(set(frames[REF].cluster))
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, len(clusters), len(clusters)), minlength=len(clusters)) for _ in range(n_boot)])
    point, boot = {}, {}
    for key, (t, p) in FIELDS.items():
        labels = sorted(set().union(*[set(d[d.involved][t]) | set(d[d.involved][p]) for d in frames.values()]))
        true_idx = [labels.index(l) for l in sorted(set(frames[REF][frames[REF].involved][t]))]
        for m, d in frames.items():
            conf = confusion_by_cluster(d, t, p, clusters, labels)
            point[m, key] = macro_f1(conf.sum(0), len(labels), true_idx)
            boot[m, key] = macro_f1(w @ conf, len(labels), true_idx)
    rows_ = []
    for m in frames:
        r = {"method": m}
        for key in FIELDS:
            r[key] = point[m, key]
            r[key + "_lo"], r[key + "_hi"] = np.percentile(boot[m, key], [2.5, 97.5])
            if m != REF:
                dd = boot[REF, key] - boot[m, key]
                r[key + "_diff"] = point[REF, key] - point[m, key]
                r[key + "_dlo"], r[key + "_dhi"] = np.percentile(dd, [2.5, 97.5])
                r[key + "_p"] = min(1.0, 2 * min(((dd <= 0).sum() + 1), ((dd >= 0).sum() + 1)) / (n_boot + 1))
        rows_.append(r)
    tab = pd.DataFrame(rows_).set_index("method")
    for fam in (tab.index.str.startswith("ours_"), ~tab.index.str.startswith("ours_")):
        idx = tab.index[fam & (tab.index != REF)]
        for key in FIELDS:
            ps = tab.loc[idx, key + "_p"].values
            tab.loc[idx, key + "_holm"] = holm(ps)
            order = np.argsort(ps)
            for r_, i in enumerate(order):
                a = 0.05 / (len(ps) - r_)
                dd = boot[REF, key] - boot[idx[i], key]
                tab.loc[idx[i], key + "_hlo"], tab.loc[idx[i], key + "_hhi"] = np.percentile(dd, [100 * a / 2, 100 * (1 - a / 2)])
    return tab, len(clusters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--fidelity", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    cases = {c["case_id"]: c for c in map(json.loads, open(args.cases))}
    plan = {cid: (c["pair_of"] or cid) for cid, c in cases.items()}
    frames = {}
    for p in sorted(Path(args.dir).glob("*.jsonl")):
        labels = {r["hadm_id"]: r for r in map(json.loads, open(p))}
        d = rows(cases, labels)
        d["cluster"] = d.case_id.map(plan)
        frames[p.stem] = d
    sets = {"all": frames}
    if args.fidelity:
        f = pd.read_csv(args.fidelity)
        bad = set(f[f.fail].case_id)
        sets["fidelity"] = {m: d[~d.case_id.isin(bad)] for m, d in frames.items()}
    pd.set_option("display.width", 250)
    for name, fr in sets.items():
        tab, nc = evaluate(fr, args.n_boot, 0)
        print(f"\n## {name}: notes={fr[REF].case_id.nunique()} plans (resampling units)={nc} B={args.n_boot}")
        for key in FIELDS:
            cols = [key, key + "_lo", key + "_hi"] + [key + s for s in ("_diff", "_dlo", "_dhi", "_p", "_holm", "_hlo", "_hhi")]
            print(f"\n# {key}")
            print(tab[cols].round(4).to_string())


if __name__ == "__main__":
    main()
