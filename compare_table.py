"""여러 라벨 파일(비교 방법, 단계 제거)을 같은 지표로 한 표에 모은다.

usage: python compare_table.py --cases data/pilot/cases.jsonl --dir data/pilot/cmp [--fidelity data/pilot/notes_gemma31_fidelity.csv]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from score_synth import rows  # 합성 채점(옛 이름 score_v2.py; 외부 검증 채점기와 이름이 겹쳐 바꿈)


def metrics(d):
    inv = d[d.involved]
    f1 = lambda t, p: f1_score(inv[t], inv[p], labels=sorted(set(inv[t])), average="macro", zero_division=0)
    ch = d[d.changed]
    imp = inv[inv.level == "implied"]
    return {"documented_F1": f1("true_doc", "pred_doc"), "inferable_F1": f1("true_inf", "pred_inf"),
            "status_F1": f1("true_status", "pred_status"), "implied_acc": (imp.true_doc == imp.pred_doc).mean(),
            "pairs_moved": (~ch.pred_status.isin(["explicit", "hedged"])).mean() if len(ch) else float("nan"),
            "recall": inv.pred_acute.mean(), "false_acute": d[~d.involved].pred_acute.mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--fidelity", default=None)
    args = ap.parse_args()
    cases = {c["case_id"]: c for c in map(json.loads, open(args.cases))}
    bad = set()
    if args.fidelity:
        f = pd.read_csv(args.fidelity)
        bad = set(f[f.fail].case_id)
    out = []
    for p in sorted(Path(args.dir).glob("*.jsonl")):
        recs = list(map(json.loads, open(p)))
        labels = {r["hadm_id"]: r for r in recs}
        d = rows(cases, labels)
        row = {"method": p.stem, "notes": len(labels), "errors": sum("error" in r for r in labels.values())}
        row.update(metrics(d))
        if bad:
            row.update({k + "_pass": v for k, v in metrics(d[~d.case_id.isin(bad)]).items()
                        if k in ("documented_F1", "status_F1")})
        out.append(row)
    print(pd.DataFrame(out).set_index("method").round(3).to_string())


if __name__ == "__main__":
    main()
