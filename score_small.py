"""작은 모델 채점(07_preregistration_final_ko.md): 교사 라벨별 학습 모델의 예측을 의사 판정과 맞춘다. 집계값만 출력한다.

usage: python score_small.py --gold data/gold_locked/gold_locked_labels.parquet --pred-dir data/small
예측 파일 pred_<teacher>.csv(hadm_id, prob), 확률 0.5 이상을 감염으로 본다. 기준 행은 pred_labeller.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from score_gold import bootstrap_diff, summarise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred-dir", required=True)
    args = ap.parse_args()
    g = pd.read_parquet(args.gold).set_index("hadm_id")
    y = g.label_binary.eq("Infection").values
    preds, rows = {}, []
    for f in sorted(Path(args.pred_dir).glob("pred_*.csv")):
        p = pd.read_csv(f).set_index("hadm_id").prob.reindex(g.index)
        name = f.stem.removeprefix("pred_")
        preds[name] = (p >= 0.5).values
        rows.append({"teacher": name, **summarise(y, preds[name]), "AUROC": roc_auc_score(y, p.values)})
    print(f"admissions={len(g)} positive={y.sum()}")
    print(pd.DataFrame(rows).set_index("teacher").round(3).to_string())
    if "labeller" in preds:
        print("\npaired bootstrap (2000, seed 0), labeller-trained minus other")
        print(bootstrap_diff(y, preds, "labeller").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
