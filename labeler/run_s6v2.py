"""S6 v2만 돌리는 실행기. 장기 단위 라벨(run_labeler.py 출력)과 hadm_id로 합쳐 채점한다.

usage: python labeler/run_s6v2.py --notes data/gold/gold_tune_notes.parquet --out data/gold/cmp_v2/s6v2.jsonl --model qwen36
이미 출력에 성공 기록이 있는 hadm_id는 건너뛴다(재시작용).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import split_note  # noqa: E402
from run_labeler import OpenAIBackend  # noqa: E402
from s6v2 import label_admission_v2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    llm = OpenAIBackend(args.base_url, args.model, max_tokens=1500)
    notes = pd.read_parquet(args.notes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["hadm_id"] for r in map(json.loads, open(out)) if "error" not in r} if out.exists() else set()
    todo = notes[~notes.hadm_id.isin(done)]
    print(f"s6v2 todo={len(todo)} done={len(done)}", flush=True)
    t0, fails = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(out, "a") as f:
        futs = {ex.submit(label_admission_v2, split_note(row.text), llm): int(row.hadm_id) for row in todo.itertuples()}
        for fut in as_completed(futs):
            try:
                rec = {"hadm_id": futs[fut], "s6v2": fut.result()}
            except Exception as e:  # 한 노트 실패가 전체를 멈추지 않게 기록만 한다
                fails += 1
                rec = {"hadm_id": futs[fut], "error": repr(e)[:300]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"n={len(todo)} fails={fails} sec={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
