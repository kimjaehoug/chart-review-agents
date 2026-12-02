"""합성 시험 표본 채점(07_preregistration_final_ko.md). 집계값만 출력한다.

주 지표: 기록된 원인 macro-F1(관여 장기). 보조: 추론 가능 원인 macro-F1, 기록 상태 macro-F1, 짝 노트 moved, 부전 재현율, 비관여 장기 오탐.
신뢰구간: 사례 단위 부트스트랩 1,000회. 비교: ours_full과의 쌍체 부트스트랩 차이, 양측 P값을 비교 방법 묶음과 단계 제거 묶음
각각 안에서 Holm으로 보정. 충실도 검사를 통과한 사례만 따로 한 번 더 보고한다.

usage: python score_synth_test.py --cases data/synth_test/cases.jsonl --dir data/synth_test/cmp --fidelity data/synth_test/notes_fidelity.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_table import metrics
from score_synth import rows

KEYS = ["documented_F1", "inferable_F1", "status_F1", "pairs_moved", "recall", "false_acute"]
REF = "ours_full"


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def evaluate(frames, n_boot, seed):
    cases = sorted(frames[REF].case_id.unique())
    rng = np.random.default_rng(seed)
    draws = [rng.choice(cases, len(cases)) for _ in range(n_boot)]
    by_case = {m: dict(tuple(d.groupby("case_id"))) for m, d in frames.items()}
    boot = {m: [] for m in frames}
    for draw in draws:
        for m in frames:
            boot[m].append(metrics(pd.concat([by_case[m][c] for c in draw if c in by_case[m]])))
    point = {m: metrics(d) for m, d in frames.items()}
    table = []
    for m in frames:
        b = pd.DataFrame(boot[m])
        row = {"method": m}
        for k in KEYS:
            row[k] = point[m][k]
            row[k + "_lo"], row[k + "_hi"] = np.nanpercentile(b[k], 2.5), np.nanpercentile(b[k], 97.5)
        if m != REF:
            d = pd.DataFrame(boot[REF])["documented_F1"].values - b["documented_F1"].values
            row["diff_doc"] = point[REF]["documented_F1"] - point[m]["documented_F1"]
            row["diff_lo"], row["diff_hi"] = np.percentile(d, 2.5), np.percentile(d, 97.5)
            row["p"] = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        table.append(row)
    t = pd.DataFrame(table).set_index("method")
    for fam in (t.index.str.startswith("ours_"), ~t.index.str.startswith("ours_")):
        idx = t.index[fam & (t.index != REF)]
        if len(idx):
            t.loc[idx, "p_holm"] = holm(t.loc[idx, "p"].values)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--fidelity", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    cases = {c["case_id"]: c for c in map(json.loads, open(args.cases))}
    frames, errors = {}, {}
    for p in sorted(Path(args.dir).glob("*.jsonl")):
        labels = {r["hadm_id"]: r for r in map(json.loads, open(p))}
        if "organs" not in next(iter(labels.values()), {}) and not any("organs" in r for r in labels.values()):
            continue
        frames[p.stem] = rows(cases, labels)
        errors[p.stem] = sum("error" in r for r in labels.values())
    print(f"cases={len(cases)} notes per method={ {m: len(set(d.case_id)) for m, d in frames.items()} } errors={errors}")
    cols = ["documented_F1", "documented_F1_lo", "documented_F1_hi", "diff_doc", "diff_lo", "diff_hi", "p_holm",
            "inferable_F1", "status_F1", "status_F1_lo", "status_F1_hi", "pairs_moved", "pairs_moved_lo", "pairs_moved_hi",
            "recall", "false_acute"]
    t = evaluate(frames, args.n_boot, 0)
    print("\n## all cases")
    print(t.reindex(columns=cols).round(3).to_string())
    if args.fidelity:
        f = pd.read_csv(args.fidelity)
        bad = set(f[f.fail].case_id)
        print(f"\n## fidelity-passing cases only (excluded {len(bad)})")
        t = evaluate({m: d[~d.case_id.isin(bad)] for m, d in frames.items()}, args.n_boot, 0)
        print(t.reindex(columns=cols).round(3).to_string())


if __name__ == "__main__":
    main()
