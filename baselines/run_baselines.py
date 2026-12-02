"""비교 방법 v0: 같은 기반 모델과 같은 출력 스키마로 최근 방법들을 근사 구현한다.

주의: 각 방법은 논문 초록 수준의 설명으로 만든 근사판이다. 본문·공개 코드와 대조해 고쳐야 한다(03 설계 12절).
- direct        : 지시 하나로 노트 전체를 라벨링 (최신 오픈 모델 + 프롬프트 기준선, Sun 2026 단일 에이전트)
- direct_think  : direct와 같고 thinking을 켬 (추론 모델 기준선)
- self_reflect  : direct 후 같은 대화에서 스스로 검토·수정 (Sun 2026 자기성찰)
- multi_agent   : 추출자 -> 별도 검토자가 문제 목록 -> 추출자가 수정 (Sun 2026 추출자-검토자)
- ayoub         : 전공의 단계(장기별 소견 정리) -> 전문의 단계(판정). 원 논문과 달리 최종 진단은 넣지 않음 (Ayoub 2026)
- clear         : 장기 개체 용어로 관련 문장(앞뒤 1문장)을 검색해 장기별로 판정 (CLEAR 2025; 동의어 생성 LLM 단계는 용어표로 대체)

v1(clear_v1, ayoub_v1, multi_agent_v1)은 CLEAR·Ayoub 본문(PMC11743751, PMC12876953)과 Sun 초록을 확인하고 맞춘 판이다.

usage: python baselines/run_baselines.py --method direct --notes ... --out ... --base-url ... --model qwen36
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "labeler"))
from pipeline import ORGAN_TERMS, ORGANS, render, split_note  # noqa: E402
from run_labeler import EXTRA_BODY, MAX_TOKENS_SCALE  # noqa: E402  백본 어댑터(라벨러와 같은 값)

DEFINITIONS = """For each organ system (cardiovascular, respiratory, renal, hepatic, coagulation, neurological), report:
- dysfunction: acute (acute dysfunction during this admission), chronic_only, none (stated absent), or not_mentioned.
- status: how the note documents the cause of the acute dysfunction.
  explicit = a sentence or diagnosis line states the cause of this organ problem;
  hedged = the same but with uncertain language (likely, presumed, felt to be);
  implied = no sentence states it, but the course makes it clear (e.g. the problem resolves when that cause is treated);
  undocumented = the note gives no cause for this organ problem. An overall admission diagnosis that is not tied to this organ is not a cause for it.
- documented_cause: infection, alternative (a non-infectious cause), or multiple (both), when status is explicit or hedged; otherwise not_stated.
- inferable_cause: infection, alternative or multiple when status is explicit, hedged or implied; otherwise none.
- evidence_ids: ids of the sentences you used.
Use only what is written in the note. If dysfunction is not acute, set status to undocumented, documented_cause to not_stated and inferable_cause to none."""

ORGAN_SCHEMA = {"type": "object", "required": ["dysfunction", "status", "documented_cause", "inferable_cause", "evidence_ids"],
                "properties": {"dysfunction": {"enum": ["acute", "chronic_only", "none", "not_mentioned"]},
                               "status": {"enum": ["explicit", "hedged", "implied", "undocumented"]},
                               "documented_cause": {"enum": ["infection", "alternative", "multiple", "not_stated"]},
                               "inferable_cause": {"enum": ["infection", "alternative", "multiple", "none"]},
                               "evidence_ids": {"type": "array", "items": {"type": "integer"}}}}
NOTE_SCHEMA = {"type": "object", "required": ORGANS, "properties": {o: ORGAN_SCHEMA for o in ORGANS}}
# 문자열이 끝나지 않고 반복되다 잘리는 일을 막으려 길이 상한을 둔다 (v0 실행에서 36/100건 JSON 깨짐)
ISSUES_SCHEMA = {"type": "object", "required": ["issues"], "properties": {"issues": {"type": "array", "maxItems": 12, "items": {
    "type": "object", "required": ["organ", "problem"],
    "properties": {"organ": {"enum": ORGANS}, "problem": {"type": "string", "maxLength": 300}}}}}}


class Client:
    def __init__(self, base_url, model, thinking=False):
        self.c = OpenAI(base_url=base_url, api_key="EMPTY", timeout=1800)
        self.model, self.thinking = model, thinking

    def chat(self, messages, schema=None, max_tokens=4000):
        kw = {"response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}} if schema else {}
        r = self.c.chat.completions.create(model=self.model, messages=messages, temperature=0.0, seed=0,
                                           max_tokens=int(max_tokens * MAX_TOKENS_SCALE) + (12000 if self.thinking else 0),
                                           extra_body={"chat_template_kwargs": {"enable_thinking": self.thinking}, **EXTRA_BODY}, **kw)
        return r.choices[0].message.content


def note_block(sents):
    return "Discharge summary (sentence ids in brackets):\n" + render(sents)


def ask_note(cl, messages):
    out = cl.chat(messages, NOTE_SCHEMA)
    return json.loads(out), out


def m_direct(cl, sents):
    msgs = [{"role": "user", "content": f"You are a physician reviewing a chart.\n{note_block(sents)}\n\n{DEFINITIONS}\nReturn JSON."}]
    return ask_note(cl, msgs)[0]


def m_self_reflect(cl, sents):
    msgs = [{"role": "user", "content": f"You are a physician reviewing a chart.\n{note_block(sents)}\n\n{DEFINITIONS}\nReturn JSON."}]
    _, first = ask_note(cl, msgs)
    msgs += [{"role": "assistant", "content": first},
             {"role": "user", "content": "Review your answer against the note and the definitions. Check each organ for errors in "
                                         "dysfunction, status and cause, correct them, and return the final JSON."}]
    return ask_note(cl, msgs)[0]


def m_multi_agent(cl, sents):
    task = f"{note_block(sents)}\n\n{DEFINITIONS}"
    ext = [{"role": "system", "content": "You are the extractor: a physician abstracting a chart."},
           {"role": "user", "content": task + "\nReturn JSON."}]
    _, draft = ask_note(cl, ext)
    rev = [{"role": "system", "content": "You are the reviewer: a senior physician auditing another physician's chart abstraction."},
           {"role": "user", "content": f"{task}\n\nThe extractor returned:\n{draft}\n\nList every field you believe is wrong, "
                                       "with the organ and the problem. Return an empty list if all fields are correct. Return JSON."}]
    try:
        issues = json.loads(cl.chat(rev, ISSUES_SCHEMA, max_tokens=2000))["issues"]
    except json.JSONDecodeError:  # 검토 출력이 깨지면 검토 의견 없음으로 둔다 (변형 내용으로 공개)
        issues = []
    if not issues:
        return json.loads(draft)
    ext += [{"role": "assistant", "content": draft},
            {"role": "user", "content": f"A reviewer raised these issues:\n{json.dumps(issues)}\n"
                                        "Re-check the note, accept or reject each issue, and return the final JSON."}]
    return ask_note(cl, ext)[0]


def m_ayoub(cl, sents):
    res = [{"role": "system", "content": "You are a resident physician presenting a case."},
           {"role": "user", "content": f"{note_block(sents)}\n\nFor each organ system (cardiovascular, respiratory, renal, hepatic, "
                                       "coagulation, neurological), summarise the relevant history, findings, laboratory values, "
                                       "treatments and course, and any cause the note gives, citing sentence ids. Be concise."}]
    summary = cl.chat(res, max_tokens=3000)
    att = [{"role": "system", "content": "You are the attending physician reviewing the resident's presentation against the chart."},
           {"role": "user", "content": f"{note_block(sents)}\n\nResident's presentation:\n{summary}\n\n{DEFINITIONS}\nReturn JSON."}]
    return ask_note(cl, att)[0]


def m_clear(cl, sents):
    out = {}
    for o in ORGANS:
        hit = {s["id"] for s in sents if re.search(ORGAN_TERMS[o], s["text"], re.I)}
        ctx = sorted({j for i in hit for j in (i - 1, i, i + 1)} & {s["id"] for s in sents})
        if not ctx:
            out[o] = {"dysfunction": "not_mentioned", "status": "undocumented", "documented_cause": "not_stated",
                      "inferable_cause": "none", "evidence_ids": []}
            continue
        part = [s for s in sents if s["id"] in ctx]
        msg = [{"role": "user", "content": f"You are a physician reviewing a chart. Retrieved passages about the {o} system:\n"
                                           f"{render(part)}\n\n{DEFINITIONS}\nAnswer for the {o} system only. Return JSON."}]
        out[o] = json.loads(cl.chat(msg, ORGAN_SCHEMA, max_tokens=1000))
    return out


# ---- v1: 본문 확인 후 원 논문 절차에 맞춘 판 (2026-11-10) ----

def m_multi_agent_v1(cl, sents):
    """Sun 2026 초록: 순차적 추출자-검토자. 검토자가 노트와 추출 결과를 보고 최종 답을 낸다 (본문 비공개, 초록 수준)."""
    task = f"{note_block(sents)}\n\n{DEFINITIONS}"
    ext = [{"role": "system", "content": "You are the extractor: a physician abstracting a chart."},
           {"role": "user", "content": task + "\nReturn JSON."}]
    _, draft = ask_note(cl, ext)
    rev = [{"role": "system", "content": "You are the reviewer: a senior physician auditing another physician's chart abstraction."},
           {"role": "user", "content": f"{task}\n\nThe extractor returned:\n{draft}\n\nVerify every field against the note, "
                                       "correct any errors, and return the final JSON."}]
    return ask_note(cl, rev)[0]


CLEAR_TARGETS = {"cardiovascular": "acute circulatory failure (shock, hypotension requiring vasopressors)",
                 "respiratory": "acute respiratory failure", "renal": "acute kidney injury",
                 "hepatic": "acute liver injury or dysfunction", "coagulation": "coagulopathy or thrombocytopenia",
                 "neurological": "acute encephalopathy or altered mental status"}
TERMS_SCHEMA = {"type": "object", "required": ["terms"], "properties": {"terms": {"type": "array", "maxItems": 40,
                                                                                  "items": {"type": "string", "maxLength": 60}}}}
_clear_terms = {}


def clear_terms(cl, organ):
    """CLEAR 개체 보강 단계: LLM이 대상 개체의 동의어·약어·관련어를 만든다(UMLS 조회와 NER 단계는 생략, 논문의 NER 제거 변형)."""
    if organ not in _clear_terms:
        msg = [{"role": "user", "content": f"List synonyms, abbreviations and closely related clinical terms that a clinician "
                                           f"would write in a discharge summary for: {CLEAR_TARGETS[organ]}. Return JSON."}]
        terms = json.loads(cl.chat(msg, TERMS_SCHEMA, max_tokens=800))["terms"]
        _clear_terms[organ] = sorted({t.strip().lower() for t in terms if len(t.strip()) >= 2})
    return _clear_terms[organ]


def m_clear_v1(cl, sents):
    """CLEAR 2025: 보강된 개체 목록으로 정규식 일치를 찾고 앞뒤 150단어 창을 잘라 장기별로 판정한다."""
    words = " ".join(s["text"] for s in sents).split()
    low = [w.lower() for w in words]
    text_low = " ".join(low)
    out = {}
    for o in ORGANS:
        spans = []
        for t in clear_terms(cl, o):
            for m in re.finditer(r"(?<!\w)" + re.escape(t) + r"(?!\w)", text_low):
                k = text_low[:m.start()].count(" ")
                spans.append((max(0, k - 150), min(len(words), k + len(t.split()) + 150)))
        if not spans:
            out[o] = {"dysfunction": "not_mentioned", "status": "undocumented", "documented_cause": "not_stated",
                      "inferable_cause": "none", "evidence_ids": []}
            continue
        merged = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        ctx = "\n...\n".join(" ".join(words[a:b]) for a, b in merged)
        msg = [{"role": "user", "content": f"You are a physician reviewing a chart. Retrieved passages about the {o} system:\n"
                                           f"{ctx}\n\n{DEFINITIONS}\nAnswer for the {o} system only. Return JSON."}]
        out[o] = json.loads(cl.chat(msg, ORGAN_SCHEMA, max_tokens=1000))
    return out


def m_ayoub_v1(cl, sents):
    """Ayoub 2026: 문장별 임상 항목 표지 -> 구조화 임상 프롬프트로 1차 판정 -> 주니어·시니어·과장 단계 추론.
    원 논문은 각 단계에 정답 최종 진단을 넣지만, 여기서는 모델 자신의 1차 판정을 넣는다(정답 누출 방지)."""
    structured = "\n".join(f"[{s['id']}] ({s['section']}) {s['text']}" for s in sents)
    first = [{"role": "user", "content": "Consider yourself an expert medical doctor and analyze the given patient details by following "
                                         f"the structural clinical approach.\nPatient information (sentence id, clinical label, text):\n"
                                         f"{structured}\n\n{DEFINITIONS}\nReturn JSON."}]
    _, draft = ask_note(cl, first)
    junior = cl.chat([{"role": "user", "content": f"You are a junior doctor evaluating the following case.\nPatient:\n{structured}\n"
                                                  f"Initial assessment:\n{draft}\nAs a junior doctor, provide your preliminary reasoning "
                                                  "for each organ system: how the findings and course relate to the assessed dysfunction "
                                                  "and cause. Be concise."}], max_tokens=2500)
    senior = cl.chat([{"role": "user", "content": f"You are a senior doctor reviewing the reasoning of a junior doctor.\nInitial assessment:\n"
                                                  f"{draft}\nPatient:\n{structured}\nJunior doctor's reasoning:\n{junior}\nRefine and "
                                                  "enhance the reasoning and evaluate whether each assessment is justified by the case."}],
                     max_tokens=2500)
    head = [{"role": "user", "content": f"You are the head doctor synthesizing the junior and senior doctors' reasoning.\nPatient:\n{structured}\n"
                                        f"Initial assessment:\n{draft}\nJunior doctor:\n{junior}\nSenior doctor:\n{senior}\n\n"
                                        f"Give the final assessment.\n{DEFINITIONS}\nReturn JSON."}]
    return ask_note(cl, head)[0]


METHODS = {"direct": m_direct, "direct_think": m_direct, "self_reflect": m_self_reflect, "multi_agent": m_multi_agent,
           "ayoub": m_ayoub, "clear": m_clear,
           "multi_agent_v1": m_multi_agent_v1, "clear_v1": m_clear_v1, "ayoub_v1": m_ayoub_v1}


def to_labels(pred):
    """채점기(score_v2.py)가 읽는 형식으로 맞춘다."""
    return {"organs": {o: {"dysfunction": p["dysfunction"], "status": p["status"] if p["dysfunction"] == "acute" else "not_applicable",
                           "documented_cause": p["documented_cause"], "inferable_cause": p["inferable_cause"],
                           "evidence_sentence_ids": p.get("evidence_ids", [])} for o, p in pred.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--notes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    cl = Client(args.base_url, args.model, thinking=args.method == "direct_think")
    fn = METHODS[args.method]
    notes = pd.read_parquet(args.notes)
    out = Path(args.out)
    done = {r["hadm_id"] for r in map(json.loads, open(out)) if "error" not in r} if out.exists() else set()
    todo = notes[~notes.hadm_id.isin(done)]
    print(f"method={args.method} todo={len(todo)} done={len(done)}", flush=True)
    t0, fails = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(out, "a") as f:
        futs = {ex.submit(fn, cl, split_note(r.text)): int(r.hadm_id) for r in todo.itertuples()}
        for fut in as_completed(futs):
            try:
                rec = {"hadm_id": futs[fut], **to_labels(fut.result())}
            except Exception as e:  # 한 노트 실패가 전체를 멈추지 않게 기록만 한다
                fails += 1
                rec = {"hadm_id": futs[fut], "error": repr(e)[:300]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
    if _clear_terms:  # CLEAR 보강 개체 목록을 공개용으로 남긴다
        json.dump(_clear_terms, open(str(out).replace(".jsonl", "_terms.json"), "w"), indent=1)
    print(f"method={args.method} n={len(todo)} fails={fails} sec={time.time() - t0:.0f}")


if __name__ == "__main__":
    main()
