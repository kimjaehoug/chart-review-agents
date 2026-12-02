"""S3b 장기 원인 추론 에이전트: 노트가 장기의 원인을 적지 않았을 때, 의사가 차트 검토에서 하듯 임상 그림으로 원인을 추론한다.

S4·S5가 기록된 원인(명시·완곡)과 경과로 암시된 원인을 정한 뒤에도 추론 가능한 원인이 없는 급성 장기에만 쓴다.
LLM은 특징값만 낸다: 활동성 감염, 감염 부위와 이 장기의 관계, 부전과 감염의 시간 관계, 이 장기를 설명하는 비감염 원인,
항균제 치료 뒤 호전. 판정은 규칙이 한다. 기록된 원인과 기록 상태는 바꾸지 않는다.
"""
import re

from pipeline import ORGAN_TERMS, RESPONSE, SECTION_PRIORITY, render, valid_ids
from s6v2 import HEAD, INFECTION_V2, MAX_V2, NEGATED_V2, PRESENTATION, TREATMENT_V2

IDS = {"type": "array", "maxItems": 10, "items": {"type": "integer"}}
S3B_SCHEMA = {"type": "object",
              "required": ["infection", "infection_site", "timing", "response_to_antimicrobials", "alternative", "alternative_basis",
                           "support_ids", "alternative_ids"],
              "properties": {
                  "infection": {"enum": ["confirmed", "suspected", "ruled_out", "history_only", "not_mentioned"]},
                  "infection_site": {"enum": ["this_organ", "systemic", "elsewhere", "not_applicable"]},
                  "timing": {"enum": ["with_or_after_infection", "before_infection", "unknown", "not_applicable"]},
                  "response_to_antimicrobials": {"enum": RESPONSE},
                  "alternative": {"type": "string", "maxLength": 120},
                  "alternative_basis": {"enum": ["stated", "evident", "none"]},
                  "support_ids": IDS, "alternative_ids": IDS}}


def s3b_sentences(sents, organ):
    """짧은 노트는 전부, 긴 노트는 이 장기 문장, 앞부분·입원 이유, 감염·항균제 문장(진단·경과 섹션 우선) 순으로 고른다."""
    if len(sents) <= MAX_V2:
        return sents
    inf = INFECTION_V2 + "|" + TREATMENT_V2

    def rank(s):
        t = s["text"] + " " + s["section"]
        if re.search(ORGAN_TERMS[organ], t, re.I):
            return 0
        if s["id"] < HEAD or any(re.search(p, s["section"], re.I) for p in PRESENTATION):
            return 1
        if re.search(inf, t, re.I):
            return 2 + next((i for i, p in enumerate(SECTION_PRIORITY) if p in s["section"]), len(SECTION_PRIORITY))
        return 9
    return sorted(sorted(sents, key=rank)[:MAX_V2], key=lambda s: s["id"])


def s3b_prompt(organ, sents):
    return (f"You are a physician reviewing a chart. The patient had acute {organ} dysfunction during this admission, and the note does not "
            f"state its cause. Use ONLY the sentences below from the discharge summary.\n{render(sents)}\n"
            f"Weigh the clinical picture as you would in chart review and report, as JSON:\n"
            "- infection: an active infection during this admission is confirmed, suspected, ruled_out, history_only, or not_mentioned.\n"
            f"- infection_site: the infection involves the {organ} system itself (this_organ), is bloodstream infection, sepsis or septic "
            "shock (systemic), is elsewhere, or not_applicable.\n"
            f"- timing: the {organ} dysfunction began with or after the infection, before it, unknown, or not_applicable.\n"
            f"- response_to_antimicrobials: the {organ} dysfunction improved when the infection was treated (yes), did not (no), or unknown.\n"
            f"- alternative: a non-infectious condition that would by itself explain the {organ} dysfunction (for example heart failure, "
            "bleeding, a drug, obstruction, volume depletion, liver disease, a stroke), as written, or empty.\n"
            "- alternative_basis: the note states that condition (stated), the findings make it evident (evident), or none.\n"
            "- support_ids: ids of up to 10 sentences that show the infection and its relation to this organ.\n"
            "- alternative_ids: ids of up to 10 sentences that show the alternative condition.")


def s3b_finish(sents, raw):
    """규칙. 감염은 부정 없이 감염 단어가 든 근거 문장이 있어야 하고, 이 장기와 이어져야(부위가 이 장기나 전신, 또는 항균제로
    호전) 하며, 부전이 감염보다 먼저 시작하지 않아야 한다. 대안은 근거 문장이 있어야 한다. 둘 다면 복합이다."""
    if raw is None:
        return "none"
    by_id = {s["id"]: s for s in sents}
    support = valid_ids(raw["support_ids"], set(by_id))
    stated = [i for i in support if re.search(INFECTION_V2, by_id[i]["text"] + " " + by_id[i]["section"], re.I)
              and not re.search(NEGATED_V2, by_id[i]["text"], re.I)]
    present = raw["infection"] in ("confirmed", "suspected") and bool(stated)
    linked = raw["infection_site"] in ("this_organ", "systemic") or raw["response_to_antimicrobials"] == "yes"
    inf = present and linked and raw["timing"] != "before_infection"
    alt = (bool(raw["alternative"].strip()) and raw["alternative_basis"] != "none"
           and bool(valid_ids(raw["alternative_ids"], set(by_id))))
    return "multiple" if inf and alt else "infection" if inf else "alternative" if alt else "none"


def infer_organs(organs, sents, llm):
    """세 번째 출력 attributed_cause(의사가 차트에서 귀속할 원인)를 더한다. 기록된 원인이나 경과로 추론 가능한 원인이 있으면
    그것을 쓰고, 없는 급성 장기만 한꺼번에 S3b에 보낸다. 기존 두 출력은 바꾸지 않는다. organs를 제자리에서 고친다."""
    for lab in organs.values():
        lab["attributed_cause"] = lab["inferable_cause"]
    todo = [o for o, lab in organs.items() if lab["dysfunction"] == "acute" and lab["inferable_cause"] == "none"]
    if not todo:
        return
    views = [s3b_sentences(sents, o) for o in todo]
    raws = llm([s3b_prompt(o, v) for o, v in zip(todo, views)], S3B_SCHEMA)
    for o, raw in zip(todo, raws):
        organs[o]["attributed_cause"] = s3b_finish(sents, raw)
        organs[o]["s3b"] = raw
