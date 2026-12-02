"""독립 판독기(09_preregistration_review_ko.md). 생성기(Gemma)·라벨러(Qwen)와 다른 계열인 gpt-oss-120b로 노트를 읽는다.
라벨러 코드(분할, 용어, 규칙)는 쓰지 않는다. 노트와 출력 문자열은 화면에 내지 않는다.

task
- read:    장기마다 급성 부전, 원인의 기록 상태, 원인 유형. --targets(csv: hadm_id, organ)를 주면 그 장기만 본다.
- locate:  대상 장기의 원인을 진술하거나 시사하는 문장 번호(중립 분할기).
- rewrite: 합성 노트에서 대상 장기의 원인 문장을 변형 양식으로 다시 쓴다(--targets: hadm_id, organ, cause, variant).

usage: python reader.py --task read --notes N.parquet --out O.jsonl --base-url URL --model reader [--targets T.csv]
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

ORGANS = ["cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological"]
ORGAN_DESC = {"cardiovascular": "cardiovascular (shock or hypotension requiring vasopressors)",
              "respiratory": "respiratory (acute respiratory failure or hypoxaemia)",
              "renal": "renal (acute kidney injury)", "hepatic": "hepatic (acute liver injury or failure)",
              "coagulation": "coagulation (thrombocytopenia or coagulopathy)",
              "neurological": "neurological (encephalopathy, delirium or reduced consciousness)"}

READ_INSTR = """You are a physician reviewing a hospital discharge summary for a research chart review. Answer from the text only.
For each organ system listed, decide:
- acute: did the patient have acute dysfunction of this organ system during this admission? (yes/no)
- status: how the summary documents the cause of THIS organ's dysfunction:
  explicit = the summary states that this organ's dysfunction was caused by a specific condition;
  hedged = it states a cause for this organ but with uncertainty (for example possibly, likely, felt to be, cannot exclude);
  implied = no statement links this organ to a cause, but the course indicates one (for example the dysfunction resolved when a condition was treated);
  admission_only = a cause is stated only for the illness or admission as a whole, not for this organ;
  none = no cause can be identified for this organ.
- cause: the cause the summary states or implies for this organ: infection, non_infectious, both, or none.
If acute is no, set status to none and cause to none.
Organ systems: {organs}

Discharge summary:
{text}"""

LOCATE_INSTR = """You are a physician reviewing a hospital discharge summary. The sentences are numbered.
List the numbers of every sentence or line that states or suggests what caused the {organ} dysfunction, including diagnosis lines that name the cause together with the organ problem. Do not list sentences that only describe the dysfunction without its cause. Return an empty list if no sentence does.

{numbered}"""

VARIANT = {
    "pronoun": "Describe the {organ} problem in one sentence without its cause, and give the cause ({cause}) in the next sentence, which must begin with 'This' or 'It' and must not name the organ.",
    "noun_phrase": "Describe the {organ} problem in one sentence without its cause, and give the cause ({cause}) in the next sentence, which must refer back to the problem with a noun phrase that does not name the organ (for example 'The deterioration' or 'This episode').",
    "hedged": "State the cause ({cause}) of the {organ} problem with clear uncertainty (for example 'possibly due to' or 'felt to be likely related to'), in a single sentence.",
    "negated": "State that the {organ} problem was not due to {cause}, and do not name any other cause for it.",
}
REWRITE_INSTR = """You are editing a synthetic discharge summary for a test of clinical language models. The sentences are numbered.
Find the sentence or sentences that state the cause of the {organ} dysfunction, which is {cause}. Replace them with new text that keeps every other fact: {instruction}
Return the numbers of the sentences you replace and the replacement text. Do not change any other sentence.

{numbered}"""


def split(text):
    """중립 분할: 줄바꿈, 그리고 마침표·물음표·느낌표 뒤 대문자나 숫자 앞."""
    out = []
    for line in text.split("\n"):
        out += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line) if s.strip()]
    return out


def numbered(sents):
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sents))


def read_schema(organs):
    one = {"type": "object", "additionalProperties": False, "required": ["acute", "status", "cause"],
           "properties": {"acute": {"enum": ["yes", "no"]},
                          "status": {"enum": ["explicit", "hedged", "implied", "admission_only", "none"]},
                          "cause": {"enum": ["infection", "non_infectious", "both", "none"]}}}
    return {"type": "object", "additionalProperties": False, "required": organs, "properties": {o: one for o in organs}}


IDS = {"type": "array", "items": {"type": "integer"}, "maxItems": 20}
LOCATE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sentence_ids"], "properties": {"sentence_ids": IDS}}
REWRITE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["sentence_ids", "replacement"],
                  "properties": {"sentence_ids": IDS, "replacement": {"type": "string", "maxLength": 1200}}}


class Client:
    def __init__(self, base_url, model, effort):
        self.c, self.model, self.effort = OpenAI(base_url=base_url, api_key="EMPTY", timeout=900), model, effort

    def __call__(self, prompt, schema, max_tokens=8000):
        r = self.c.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=0.0, seed=0, max_tokens=max_tokens,
            response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
            extra_body={"reasoning_effort": self.effort})
        return json.loads(r.choices[0].message.content)


def job(task, row, tgt, llm):
    if task == "read":
        organs = [tgt["organ"]] if tgt is not None else ORGANS
        p = READ_INSTR.format(organs="; ".join(ORGAN_DESC[o] for o in organs), text=row.text)
        return {"read": llm(p, read_schema(organs))}
    sents = split(row.text)
    if task == "locate":
        ids = llm(LOCATE_INSTR.format(organ=tgt["organ"], numbered=numbered(sents)), LOCATE_SCHEMA)["sentence_ids"]
        return {"organ": tgt["organ"], "sentence_ids": sorted({i for i in ids if 0 <= i < len(sents)}), "n_sentences": len(sents)}
    instr = VARIANT[tgt["variant"]].format(organ=tgt["organ"], cause=tgt["cause"])
    out = llm(REWRITE_INSTR.format(organ=tgt["organ"], cause=tgt["cause"], instruction=instr, numbered=numbered(sents)), REWRITE_SCHEMA)
    ids = sorted({i for i in out["sentence_ids"] if 0 <= i < len(sents)})
    if not ids:
        raise ValueError("no sentence located")
    new = row.text
    for k, i in enumerate(ids):  # 첫 문장 자리에 대체문을 넣고 나머지는 지운다. 다른 글자는 그대로 둔다
        new = new.replace(sents[i], out["replacement"].strip() if k == 0 else "", 1)
    return {"organ": tgt["organ"], "variant": tgt["variant"], "replaced": len(ids), "text": new}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["read", "locate", "rewrite"])
    ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    notes = pd.read_parquet(args.notes).set_index("hadm_id")
    if args.targets:
        t = pd.read_csv(args.targets)
        items = [(int(r.hadm_id), r._asdict()) for r in t.itertuples(index=False)]
    else:
        items = [(int(h), None) for h in notes.index]
    key = lambda h, tg: f"{h}|{tg.get('variant', '')}" if tg else str(h)  # noqa: E731
    out = Path(args.out)
    done = {r["key"] for r in map(json.loads, open(out)) if "error" not in r} if out.exists() else set()
    items = [(h, tg) for h, tg in items if key(h, tg) not in done]
    llm = Client(args.base_url, args.model, args.effort)
    t0, fails = time.time(), 0
    with ThreadPoolExecutor(args.workers) as ex, open(out, "a") as f:
        futs = {ex.submit(job, args.task, notes.loc[h], tg, llm): (h, tg) for h, tg in items}
        for fu in as_completed(futs):
            h, tg = futs[fu]
            try:
                rec = {"key": key(h, tg), "hadm_id": h, **fu.result()}
            except Exception as e:  # 한 노트 실패가 전체를 멈추지 않게 기록만 한다
                fails += 1
                rec = {"key": key(h, tg), "hadm_id": h, "error": repr(e)[:300]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
    print(f"task={args.task} n={len(items)} fails={fails} sec={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
