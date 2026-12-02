"""입원 단위 직접 질문 비교 방법(direct_admission). S6 v2와 같은 질문을 노트 전체에 한 번에 묻는다.

S6 v2의 단계 구조(특징값 추출 + 규칙 판정)가 질문 자체를 바꾼 효과 이상을 내는지 보기 위한 기준선이다.
출력은 {"hadm_id", "direct_admission": {"attributed": "infection" | "none", ...}}.
usage: python baselines/direct_admission.py --notes ... --out ... --base-url ... --model qwen36
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines import Client, note_block  # noqa: E402
from pipeline import split_note  # noqa: E402

SCHEMA = {"type": "object", "required": ["infection_cause", "evidence_ids"],
          "properties": {"infection_cause": {"type": "boolean"},
                         "evidence_ids": {"type": "array", "maxItems": 10, "items": {"type": "integer"}}}}


def ask(cl, sents):
    msgs = [{"role": "user", "content": f"You are a physician reviewing a chart.\n{note_block(sents)}\n\n"
             "Question: was infection the cause of the acute illness or acute organ dysfunction in this admission? "
             "Answer true if infection caused or drove it, false if the acute illness was due to something else or there was no active infection. "
             "evidence_ids: ids of up to 10 key sentences you used. Use only what is written in the note. Return JSON."}]
    out = json.loads(cl.chat(msgs, SCHEMA, max_tokens=600))
    return {"attributed": "infection" if out["infection_cause"] else "none", "evidence_sentence_ids": out["evidence_ids"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    cl = Client(args.base_url, args.model)
    notes = pd.read_parquet(args.notes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["hadm_id"] for r in map(json.loads, open(out)) if "error" not in r} if out.exists() else set()
    todo = notes[~notes.hadm_id.isin(done)]
    print(f"method=direct_admission todo={len(todo)} done={len(done)}", flush=True)
    t0, fails = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(out, "a") as f:
        futs = {ex.submit(ask, cl, split_note(r.text)): int(r.hadm_id) for r in todo.itertuples()}
        for fut in as_completed(futs):
            try:
                rec = {"hadm_id": futs[fut], "direct_admission": fut.result()}
            except Exception as e:  # 한 노트 실패가 전체를 멈추지 않게 기록만 한다
                fails += 1
                rec = {"hadm_id": futs[fut], "error": repr(e)[:300]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"method=direct_admission n={len(todo)} fails={fails} sec={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
