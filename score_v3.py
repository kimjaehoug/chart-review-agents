"""라벨러 v0.7(S0 구조 에이전트 + S3b 장기 귀속) 채점(10_preregistration_v07_ko.md). 집계값만 출력한다.

09의 채점 코드(score_review.py)를 그대로 쓰고, 라벨러 출력 경로만 v0.7 출력(data/v3)으로 바꾼다. 비교 방법 출력은 그대로다.
라벨러의 장기 원인은 attributed_cause(의사 귀속)를 쓴다: 실제 노트의 의사 기록·정형 자료·장기 결합 귀속(A, B).
C1·C2·D는 기록 상태와 기록된 원인만 쓰므로 attributed_cause와 무관하다.

usage: python score_v3.py --part A|B|C1|C2|D
"""
import argparse
import json
from pathlib import Path

import score_review as sr

V3 = Path("data/v3")
MAP = {"data/gold_locked/cmp/ours_full.jsonl": V3 / "gold_locked/ours_full.jsonl",
       "data/hallym_nonicu/cmp/ours_full.jsonl": V3 / "hallym_nonicu/ours_full.jsonl",
       "data/synth_test/cmp/ours_full.jsonl": V3 / "synth_test/ours_full.jsonl",
       "data/edits/cmp_orig/ours_full.jsonl": V3 / "edits_orig/ours_full.jsonl",
       "data/edits/cmp_edit/ours_full.jsonl": V3 / "edits_edit/ours_full.jsonl",
       "data/review/cmp_challenge/ours_full.jsonl": V3 / "challenge/ours_full.jsonl",
       "data/review/cmp_neutral/ours_full.jsonl": V3 / "neutral/ours_full.jsonl"}
_load = sr.load


def load(f):
    f = str(f)
    if f not in MAP:
        return _load(f)
    out = {}
    for r in map(json.loads, open(MAP[f])):
        if "error" not in r:
            for lab in r["organs"].values():
                lab["inferable_cause"] = lab.get("attributed_cause", lab["inferable_cause"])
        out[r["hadm_id"]] = r
    return out


sr.load = load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["A", "B", "C1", "C2", "D"])
    args = ap.parse_args()
    {"A": sr.part_a, "B": sr.part_b, "C1": sr.part_c1, "C2": sr.part_c2, "D": sr.part_d}[args.part]()


if __name__ == "__main__":
    main()
