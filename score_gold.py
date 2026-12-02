"""의사 판정(입원 단위) 채점: 라벨 파일들을 감염 귀속 여부로 묶어 의사 판정과 맞춘다. 집계값만 출력한다(노트 원문 출력 없음).

usage: python score_gold.py --gold data/gold/gold_tune_labels.parquet --dir data/gold/cmp
입원 단위 감염 귀속: 급성으로 침범된 장기 가운데 하나 이상의 원인이 감염 또는 복합.
  inferable  = 추론 가능한 원인 기준 (주 정의)
  documented = 기록된 원인 기준
S6 입원 단위 출력이 있는 라벨(우리 라벨러)은 행을 하나 더 낸다(<method>+S6). 사전에 정한 결합 규칙:
  장기 단위로 감염이 귀속되거나, 급성 장기 부전이 하나 이상 있고 S6가 전신 감염(sepsis)을 부정 없이 기록했으면 감염.
비교 방법은 원인을 장기에 묶도록 강제되지 않으므로 장기 출력만으로 채점한다.
의사 판정 Definite·Possible = 감염, 그 밖 = 감염 아님. 실행 실패는 감염 아님으로 센다(놓친 것으로 처리).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

INF = {"infection", "multiple"}


# 결합에는 S6의 전신 감염(sepsis) 출력을 쓴다. 감염 존재(inferable)만으로는 의사 판정과 맞지 않았다(조정 절반 κ 0.11).
S6_FIELD = {"inferable_cause": "sepsis", "documented_cause": "sepsis"}


def admission_pred(rec, field, use_s6=False):
    if "error" in rec:
        return False
    organs = rec["organs"].values()
    if any(o["dysfunction"] == "acute" and o.get(field) in INF for o in organs):
        return True
    return (use_s6 and any(o["dysfunction"] == "acute" for o in organs)
            and rec["admission"][S6_FIELD[field]] == "infection")


def summarise(y, p):
    y, p = pd.Series(y, dtype=bool), pd.Series(p, dtype=bool)
    tp, tn = (y & p).sum(), (~y & ~p).sum()
    return {"sens": tp / y.sum(), "spec": tn / (~y).sum(), "acc": (y == p).mean(),
            "F1": f1_score(y, p), "kappa": cohen_kappa_score(y, p), "pred_pos": p.mean()}


def bootstrap_diff(y, preds, ref, n_boot=2000, seed=0):
    """기준 방법과 각 비교 방법의 κ·F1 차이(기준 - 비교), 입원을 다시 뽑는 짝지은 부트스트랩 95% 구간."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=bool)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    out = []
    for m, p in preds.items():
        if m == ref:
            continue
        for name, fn in (("kappa", cohen_kappa_score), ("F1", f1_score)):
            point = fn(y, preds[ref]) - fn(y, p)
            d = [fn(y[i], preds[ref][i]) - fn(y[i], p[i]) for i in idx]
            out.append({"vs": m, "metric": name, "diff": point, "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref", help="부트스트랩 기준 행 이름(예: ours_full+S6). 추론 가능 기준으로 비교한다.")
    args = ap.parse_args()
    g = pd.read_parquet(args.gold).set_index("hadm_id")
    truth = g.label_binary.eq("Infection")
    print(f"admissions={len(g)} physician infection={truth.sum()} ({truth.mean():.3f})")
    rows, preds = [], {}
    for f in sorted(Path(args.dir).glob("*.jsonl")):
        recs = {r["hadm_id"]: r for r in map(json.loads, open(f))}
        ids = [h for h in g.index if h in recs]
        has_s6 = any("admission" in recs[h] for h in ids)
        for use_s6 in ((False, True) if has_s6 else (False,)):
            row = {"method": f.stem + ("+S6" if use_s6 else ""), "n": len(ids), "errors": sum("error" in recs[h] for h in ids)}
            if len(ids) == len(g):
                preds[row["method"]] = np.array([admission_pred(recs[h], "inferable_cause", use_s6) for h in g.index])
            for field, tag in (("inferable_cause", "inf"), ("documented_cause", "doc")):
                s = summarise(truth[ids].values, [admission_pred(recs[h], field, use_s6) for h in ids])
                row.update({f"{k}_{tag}": v for k, v in s.items()})
            # 의사 판정 확실도별 민감도(추론 가능 기준)
            for grade in ("Definite", "Possible"):
                sub = [h for h in ids if g.label_3class[h] == grade]
                if sub:
                    row[f"sens_{grade.lower()}"] = sum(admission_pred(recs[h], "inferable_cause", use_s6) for h in sub) / len(sub)
            rows.append(row)
    cols = ["n", "errors", "F1_inf", "kappa_inf", "sens_inf", "spec_inf", "pred_pos_inf", "F1_doc", "kappa_doc",
            "sens_doc", "spec_doc", "sens_definite", "sens_possible"]
    print(pd.DataFrame(rows).set_index("method")[cols].round(3).to_string())
    if args.ref:
        print(f"\npaired bootstrap (2000, seed 0), {args.ref} minus comparator, inferable definition")
        print(bootstrap_diff(truth.values, preds, args.ref).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
