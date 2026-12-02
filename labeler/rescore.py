"""저장된 trace(후보별 S3 원본 특징값)로 S4·S5 규칙만 다시 적용한다. GPU와 LLM 호출이 필요 없다.

usage: python labeler/rescore.py --notes data/pilot/notes_gemma31.parquet --labels data/pilot/labels_qwen36_full.jsonl \
           --out data/pilot/labels_qwen36_full_rescored.jsonl [--no-s5]
S1에서 급성이 아니라고 본 장기는 trace가 없으므로 그대로 둔다. llm_status 대조군은 LLM이 필요해 여기서 다시 만들 수 없다.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import FREE_CANDIDATE, Config, candidates, finish, s6_finish, split_note  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-s5", action="store_true")
    args = ap.parse_args()
    cfg = Config(use_s5=not args.no_s5)
    notes = pd.read_parquet(args.notes).set_index("hadm_id").text
    with open(args.out, "w") as f:
        for rec in map(json.loads, open(args.labels)):
            if "error" not in rec:
                sents = split_note(notes[rec["hadm_id"]])
                for organ, lab in rec["organs"].items():
                    if "trace" not in lab:
                        continue
                    by_key = {c["key"]: c for c in candidates(organ) + [FREE_CANDIDATE]}
                    cands = [by_key[t["key"]] for t in lab["trace"]]
                    rec["organs"][organ] = finish(organ, sents, cands, [t["s3"] for t in lab["trace"]], cfg)
                if "admission" in rec:
                    rec["admission"] = s6_finish(sents, rec["admission"].get("trace"))
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
