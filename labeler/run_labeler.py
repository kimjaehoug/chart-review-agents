"""라벨러 실행기: OpenAI 호환 서버(vllm serve)에 노트들을 동시에 보낸다.

usage: python labeler/run_labeler.py --notes data/pilot/notes_gemma31.parquet --out data/pilot/labels_qwen36.jsonl \
           --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.6-35B-A3B [--no-anchors] [--no-scripts] [--llm-status] [--no-s5]
이미 출력에 성공 기록이 있는 hadm_id는 건너뛴다(재시작용).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import Config, label_note  # noqa: E402


# 백본 어댑터(08_preregistration_backbone_ko.md): 백본 비교에서 모든 방법에 똑같이 적용한다. 설정하지 않으면 동작이 바뀌지 않는다.
MAX_TOKENS_SCALE = float(os.environ.get("LLM_MAX_TOKENS_SCALE", "1"))
EXTRA_BODY = json.loads(os.environ.get("LLM_EXTRA_BODY", "{}"))


class OpenAIBackend:
    """(prompts, schema) -> list[dict]. 구조화 출력으로 JSON 스키마를 강제하고 thinking은 끈다."""

    def __init__(self, base_url, model, max_tokens=800, seed=0, thinking=False):
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=600)
        self.model, self.max_tokens, self.seed, self.thinking = model, max_tokens, seed, thinking

    def one(self, prompt, schema, max_tokens=None):
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0.0,
            max_tokens=int((max_tokens or self.max_tokens) * MAX_TOKENS_SCALE), seed=self.seed,
            response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
            extra_body={"chat_template_kwargs": {"enable_thinking": self.thinking}, **EXTRA_BODY})
        return json.loads(r.choices[0].message.content)

    def __call__(self, prompts, schema, max_tokens=None):
        with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
            return list(ex.map(lambda p: self.one(p, schema, max_tokens), prompts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=32, help="동시에 처리할 노트 수")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--no-anchors", action="store_true")
    ap.add_argument("--no-scripts", action="store_true")
    ap.add_argument("--llm-status", action="store_true")
    ap.add_argument("--no-s5", action="store_true")
    ap.add_argument("--no-s0-agent", action="store_true", help="머리글 정규식만 쓴다(등록 v0.6 동작)")
    ap.add_argument("--no-s3b", action="store_true", help="원인이 적히지 않은 장기의 추론을 끈다(등록 v0.6 동작)")
    ap.add_argument("--context", action="store_true", help="앵커 다음 문장과 지시 명사구 연결(개발용, 기본 꺼짐)")
    args = ap.parse_args()

    cfg = Config(use_anchors=not args.no_anchors, use_scripts=not args.no_scripts, llm_status=args.llm_status,
                 use_s5=not args.no_s5, use_s0_agent=not args.no_s0_agent, use_s3b=not args.no_s3b,
                 use_context=args.context)
    llm = OpenAIBackend(args.base_url, args.model, thinking=args.thinking)
    notes = pd.read_parquet(args.notes)
    out = Path(args.out)
    # 실패 기록은 다시 시도한다(점수 계산은 hadm_id별 마지막 기록을 쓴다)
    done = {r["hadm_id"] for r in map(json.loads, open(out)) if "error" not in r} if out.exists() else set()
    todo = notes[~notes.hadm_id.isin(done)]
    print(f"config={cfg} todo={len(todo)} done={len(done)}", flush=True)

    t0, fails = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(out, "a") as f:
        futs = {ex.submit(label_note, row.text, llm, cfg): int(row.hadm_id) for row in todo.itertuples()}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = {"hadm_id": futs[fut], **fut.result()}
            except Exception as e:  # 한 노트 실패가 전체를 멈추지 않게 기록만 한다
                fails += 1
                rec = {"hadm_id": futs[fut], "error": repr(e)[:300]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)} sec={time.time() - t0:.0f}", flush=True)
    print(f"n={len(todo)} fails={fails} sec={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
