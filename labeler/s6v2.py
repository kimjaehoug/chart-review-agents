"""S6 v2 입원 단위 감염 추론: 의사가 차트를 보며 하는 근거 저울질을 단계로 둔다(03_labeler_design_ko.md 13절).

v1(pipeline.py S6)은 감염이 적혔는지만 물었다. 그런데 다른 이유로 입원해 중환자실에서 생긴 감염도 노트에 적히므로,
감염의 존재만으로는 "이번 급성 악화나 입원이 감염 때문인가"를 가리지 못한다(한림 중환자실 v1 진단, 비감염성 주진단의 80%에 감염 기록).
v2는 LLM이 특징값만 낸다: 입원의 주된 문제, 감염 발생 시점(입원 시 / 입원 중), 감염의 역할, 항균제, 미생물 결과, 비감염성 주원인.
판정은 규칙이 한다. 출력 두 가지:
  attributed: 감염이 이번 입원 중 급성 장기 부전의 원인이다(시점 무관; 의사 판정 정답과 같은 개념)
  principal:  감염이 입원 시 있었고 이번 입원의 주된 이유다(주진단 정답과 같은 개념)
pipeline.py(v1 동결)는 고치지 않는다.
"""
import re

from clinical_scripts import INFECTION_ANY, TREATMENT
from pipeline import NEGATED, RESPONSE, SECTION_PRIORITY, render, valid_ids

MAX_V2 = 160
HEAD = 30  # 노트 앞부분(주호소·현병력)은 입원 이유를 담으므로 항상 넣는다
INFECTION_V2 = INFECTION_ANY + "|패혈|감염|폐렴|균혈증|진균혈증|농양|봉와직염|요로 ?감염|신우신염|담관염|뇌수막염|결핵|코로나"
TREATMENT_V2 = TREATMENT["infection"] + "|항생제|항균제|항진균제|배농"
NEGATED_V2 = NEGATED + "|의증 ?배제|배제됨|아님|없음|과거력|기왕력|예방적"
PRESENTATION = ("chief complaint", "history of present", "reason for", "주호소", "현병력", "입원 ?사유", "주진단", "진단명")

# 근거 id를 끝없이 나열하다 출력 한도에서 JSON이 잘리는 일을 막는다(개발 실행 14/1801건)
IDS = {"type": "array", "maxItems": 10, "items": {"type": "integer"}}
V2_SCHEMA = {"type": "object",
             "required": ["presenting_problem", "presenting_problem_type", "infection", "infection_onset", "infection_role",
                          "antimicrobials", "microbiology", "noninfectious_main_cause", "support_ids", "against_ids", "entity"],
             "properties": {
                 "presenting_problem": {"type": "string"},
                 "presenting_problem_type": {"enum": ["infection", "non_infectious", "unclear"]},
                 "infection": {"enum": ["confirmed", "suspected", "ruled_out", "history_only", "not_mentioned"]},
                 "infection_onset": {"enum": ["present_on_admission", "developed_during_stay", "unknown", "not_applicable"]},
                 "infection_role": {"enum": ["main_reason", "contributing", "complication", "not_applicable"]},
                 "antimicrobials": {"enum": RESPONSE},
                 "microbiology": {"enum": ["positive", "negative", "not_reported"]},
                 "noninfectious_main_cause": {"type": "string"},
                 "support_ids": IDS, "against_ids": IDS,
                 "entity": {"type": "string"}}}


def v2_sentences(sents):
    """짧은 노트는 전부, 긴 노트는 앞부분·입원 이유 섹션·진단과 경과 섹션의 감염·항균제 문장을 우선해 고른다."""
    if len(sents) <= MAX_V2:
        return sents
    pat = INFECTION_V2 + "|" + TREATMENT_V2

    def rank(s):
        if s["id"] < HEAD or any(re.search(p, s["section"], re.I) for p in PRESENTATION):
            return 0
        if re.search(pat, s["text"] + " " + s["section"], re.I):
            return 1 + next((i for i, p in enumerate(SECTION_PRIORITY) if p in s["section"]), len(SECTION_PRIORITY))
        return 9
    return sorted(sorted(sents, key=rank)[:MAX_V2], key=lambda s: s["id"])


def v2_prompt(sents):
    return (f"You are a physician reviewing a chart. Use ONLY the sentences below from one discharge summary. Do not assume anything not written.\n"
            f"{render(sents)}\n"
            "Weigh the evidence the way you would in chart review and report what is written, as JSON:\n"
            "- presenting_problem: the main problem that brought the patient to this admission, as written.\n"
            "- presenting_problem_type: infection if that problem is an infection or sepsis, non_infectious if it is something else "
            "(e.g. stroke, bleeding, myocardial infarction, trauma, surgery, cancer, overdose), unclear otherwise.\n"
            "- infection: confirmed (stated as a diagnosis), suspected (presumed, likely, treated as possible infection), "
            "ruled_out (considered and excluded), history_only (past infection only), or not_mentioned.\n"
            "- infection_onset: present_on_admission if the infection was present or suspected at presentation, "
            "developed_during_stay if it arose later in the hospital stay, unknown, or not_applicable if no active infection.\n"
            "- infection_role: main_reason if the infection drove this admission or the acute deterioration, contributing if it added to "
            "another main problem, complication if it was a secondary event during care for another problem, not_applicable if none.\n"
            "- antimicrobials: antibiotics or antifungals were given to treat infection (yes), explicitly not given or stopped because "
            "infection was excluded (no), or unknown. Prophylaxis is not treatment.\n"
            "- microbiology: a clinically relevant positive culture or test (positive), cultures negative (negative), or not_reported.\n"
            "- noninfectious_main_cause: a non-infectious cause the note gives as the main explanation of the acute illness, or empty.\n"
            "- support_ids / against_ids: ids of up to 10 key sentences for and against infection as the cause.\n"
            "- entity: the infection as written, or empty.")


def v2_finish(sents, raw):
    """규칙. 감염이 근거 문장으로 확인되어야 하고(v1과 같은 부정 검사), 그 위에 역할·시점·주문제로 귀속을 정한다."""
    none = {"present": False, "attributed": "none", "principal": "none"}
    if raw is None:
        return none
    by_id = {s["id"]: s for s in sents}
    support = valid_ids(raw["support_ids"], set(by_id))
    stated = [i for i in support if re.search(INFECTION_V2, by_id[i]["text"] + " " + by_id[i]["section"], re.I)
              and not re.search(NEGATED_V2, by_id[i]["text"], re.I)]
    treated = [i for i in support if re.search(TREATMENT_V2, by_id[i]["text"], re.I)]
    excluded = raw["infection"] in ("ruled_out", "history_only")
    present = ((raw["infection"] in ("confirmed", "suspected") and bool(stated))
               or (not excluded and raw["antimicrobials"] == "yes" and bool(treated)))
    alt = bool(raw["noninfectious_main_cause"].strip())
    role, onset, ptype = raw["infection_role"], raw["infection_onset"], raw["presenting_problem_type"]
    attributed = present and (role == "main_reason" or (role in ("contributing", "complication") and not alt))
    principal = (present and onset != "developed_during_stay" and ptype != "non_infectious"
                 and (ptype == "infection" or role == "main_reason"))
    return {"present": present, "attributed": "infection" if attributed else "none",
            "principal": "infection" if principal else "none",
            "evidence_sentence_ids": sorted(set(stated + treated)), "trace": raw}


def label_admission_v2(sents, llm):
    view = v2_sentences(sents)
    return v2_finish(sents, llm([v2_prompt(view)], V2_SCHEMA)[0] if view else None)
