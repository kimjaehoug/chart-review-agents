"""쌍 편집 채점(07_preregistration_final_ko.md). 집계값만 출력한다.

주 지표: 원문에서 대상 장기를 명시·완곡으로 라벨링한 경우 가운데, 편집 노트에서 명시·완곡을 벗어난 비율(moved).
보조: 대상 장기의 편집 뒤 상태 분포(암시로 옮긴 비율), 대상이 아닌 장기의 상태가 바뀐 비율(stability; 낮을수록 안정),
원문에서 명시·완곡으로 라벨링한 비율(eligible). 부트스트랩은 노트 단위 1,000회.

usage: python score_edits.py --edits data/edits/edits.csv --orig-dir data/edits/cmp_orig --edit-dir data/edits/cmp_edit
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

STATED = ("explicit", "hedged")


def status(rec, organ):
    if "error" in rec:
        return "error"
    o = rec["organs"][organ]
    return o["status"] if o["dysfunction"] == "acute" else "not_acute"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edits", required=True)
    ap.add_argument("--orig-dir", required=True)
    ap.add_argument("--edit-dir", required=True)
    args = ap.parse_args()
    m = pd.read_csv(args.edits)
    rng = np.random.default_rng(0)
    rows = []
    for f in sorted(Path(args.orig_dir).glob("*.jsonl")):
        e = Path(args.edit_dir) / f.name
        if not e.exists():
            continue
        A = {r["hadm_id"]: r for r in map(json.loads, open(f))}
        B = {r["hadm_id"]: r for r in map(json.loads, open(e))}
        d = []
        for r in m.itertuples():
            a, b = A.get(r.hadm_id, {"error": 1}), B.get(r.hadm_id, {"error": 1})
            sa, sb = status(a, r.organ), status(b, r.organ)
            others = [o for o in ("cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological") if o != r.organ]
            changed = np.mean([status(a, o) != status(b, o) for o in others]) if "error" not in a and "error" not in b else np.nan
            d.append({"eligible": sa in STATED, "moved": sb not in STATED, "to_implied": sb == "implied", "other_changed": changed,
                      "error": "error" in a or "error" in b})
        d = pd.DataFrame(d)
        el = d[d.eligible]
        boot = [el.moved.values[rng.integers(0, len(el), len(el))].mean() for _ in range(1000)] if len(el) else [np.nan]
        rows.append({"method": f.stem, "pairs": len(d), "errors": int(d.error.sum()), "eligible": len(el),
                     "moved": el.moved.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
                     "to_implied": el.to_implied.mean(), "other_changed": d.other_changed.mean()})
    print(pd.DataFrame(rows).set_index("method").round(3).to_string())


if __name__ == "__main__":
    main()
