"""임상 추론 구조 라벨러 (설계: 03_labeler_design_ko.md).

S0 문장·섹션 분할 -> S1 문제 표상(장기별 앵커) -> S2 질환 스크립트 후보 -> S3 후보별 근거 검증(LLM)
-> S4 인과 판정(규칙) -> S5 인지 오류 점검(규칙) -> S6 입원 단위 감염(LLM 특징값 + 규칙).
LLM은 특징값만 내고 기록 상태는 규칙이 정한다.

llm은 (prompts, schema) -> list[dict] 호출 가능 객체다. Config의 스위치로 단계별 제거 실험을 한다.
"""
import json
import re
from dataclasses import dataclass

from clinical_scripts import ALLOWED_TYPES, INFECTION_ANY, TREATMENT, candidates, listed_cue

ORGANS = ["cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological"]
ORGAN_TERMS = {
    "cardiovascular": r"hypotens|shock|vasopress|pressor|norepinephrine|levophed|vasopleg|hemodynamic|haemodynamic|cardiovascular|\bmap\b",
    "respiratory": r"respirat|hypox|intubat|ventilat|oxygen requirement|\bards\b|pulmonary|bipap|hypercapn|dyspn",
    "renal": r"kidney|renal|\baki\b|creatinine|oligur|anuri|dialysis|\bcrrt\b|nephro|uropathy",
    "hepatic": r"liver|hepat|bilirubin|jaundic|transaminas|cholesta",
    "coagulation": r"coagul|thrombocytop|platelet|\binr\b|\bdic\b|\bhit\b",
    "neurological": r"neurolog|mental status|encephalopath|delirium|confus|obtund|\bgcs\b|letharg|unrespons|stroke|seizure|somnolen|coma\b",
}
HEADER = re.compile(r"^\s*([A-Z][A-Za-z /&-]{2,50}):\s*(.*)$")
SECTION_PRIORITY = ("discharge diagnos", "brief hospital course", "hospital course")
MAX_ANCHORS = 15
TEMPORAL = ["before_or_at_onset", "after", "unknown"]
RESPONSE = ["yes", "no", "unknown"]

S1_SCHEMA = {"type": "object", "required": ["dysfunction", "anchor_ids"], "properties": {
    "dysfunction": {"enum": ["acute", "chronic_only", "none", "not_mentioned"]},
    "anchor_ids": {"type": "array", "items": {"type": "integer"}}}}
S3_SCHEMA = {"type": "object", "required": ["direct_link", "hedged", "temporal", "response_to_treatment", "support_ids", "against_ids", "entity"],
             "properties": {"direct_link": {"type": "boolean"}, "hedged": {"type": "boolean"}, "temporal": {"enum": TEMPORAL},
                            "response_to_treatment": {"enum": RESPONSE}, "support_ids": {"type": "array", "items": {"type": "integer"}},
                            "against_ids": {"type": "array", "items": {"type": "integer"}}, "entity": {"type": "string"}}}
S4_SCHEMA = {"type": "object", "required": ["status"], "properties": {"status": {"enum": ["explicit", "hedged", "implied", "undocumented"]}}}


@dataclass
class Config:
    """단계 제거 실험 스위치. 기본값이 전체 모형이다."""
    use_anchors: bool = True    # False: S1 제거, 노트 전체를 S3에 준다
    use_scripts: bool = True    # False: S2 제거, 자유 후보 하나만 시험한다
    llm_status: bool = False    # True: S4 규칙 대신 LLM이 기록 상태를 판정한다
    use_s5: bool = True         # False: 앵커 없는 근거 강등과 호환 표를 끈다
    use_s0_agent: bool = True   # False: 머리글 정규식만으로 섹션을 잡는다(등록 v0.6 동작)
    use_s3b: bool = True        # False: 원인이 적히지 않은 장기의 추론을 하지 않는다(등록 v0.6 동작)
    use_context: bool = False   # True: 앵커 다음 문장과 지시 명사구 연결(개발에서 기록 상태를 낮춰 쓰지 않는다)


SPLIT = r"(?<!\b[A-Z]\.)(?<=[.!?])\s+"  # 한 글자 약어 뒤("E. coli", "S. aureus")에서는 나누지 않는다


def split_note(text, headings=None):
    """S0: 줄 단위로 섹션을 잡고 문장 번호를 준다.
    headings({줄 번호: "section"|"problem"})를 주면 그 줄을 섹션 또는 문제 머리글로 본다. 문제 머리글은 다음 섹션
    머리글까지 이어지고, 섹션 이름은 "섹션 / 문제"가 된다. 머리글 줄의 글은 그 문제의 문장으로도 남긴다."""
    section, problem, out = "unknown", None, []
    for k, line in enumerate(text.splitlines()):
        kind = (headings or {}).get(k)
        m = HEADER.match(line)
        if kind == "problem":
            problem = heading_text(line)
        elif m or kind == "section":
            section, problem = (m.group(1) if m else heading_text(line)).lower(), None
            if m:
                line = m.group(2)
        sec = f"{section} / {problem.lower()}" if problem else section
        for s in re.split(SPLIT, line.strip()):
            if s:
                out.append({"id": len(out), "section": sec, "text": s})
    return out


def heading_text(line):
    """머리글 줄에서 표시(#, 번호, 글머리표)를 떼고 콜론·대시 앞, 길면 앞 여덟 단어를 머리글로 쓴다."""
    t = re.sub(r"^\s*(?:#+|\d+[.)]|[-*•]+|\(?[a-z]\))\s*", "", line).strip()
    t = re.split(r"\s*(?::|\s-\s|\s–\s|\s—\s)", t, maxsplit=1)[0]
    return " ".join(t.split()[:8]) or "unknown"


S0_SCHEMA = {"type": "object", "required": ["section_lines", "problem_lines"], "properties": {
    "section_lines": {"type": "array", "items": {"type": "integer"}, "maxItems": 80},
    "problem_lines": {"type": "array", "items": {"type": "integer"}, "maxItems": 150}}}
S0_LINE_CHARS = 100


def s0_prompt(lines):
    shown = "\n".join(f"[{k}] {l[:S0_LINE_CHARS]}" for k, l in enumerate(lines) if l.strip())
    return ("You are reading the layout of one hospital discharge summary. The lines are numbered (long lines are cut).\n"
            f"{shown}\n"
            "Return the numbers of lines that open a section of the summary (for example 'Brief Hospital Course', 'Discharge Diagnosis', "
            "'Assessment and Plan'), and the numbers of lines that open one problem in a problem-based list (for example '# Acute kidney "
            "injury', '1) Hypotension -', 'AKI:'), whatever their formatting. Do not list ordinary sentences. Use only numbers shown. Return JSON.")


def s0_agent(text, llm):
    """S0 구조 에이전트: 노트 형식과 관계없이 섹션과 문제 머리글 줄을 찾는다. 실패하면 정규식 분할로 돌아간다."""
    lines = text.splitlines()
    try:
        r = llm([s0_prompt(lines)], S0_SCHEMA, max_tokens=1500)[0]
    except Exception:  # 구조를 못 읽어도 라벨링은 계속한다
        return split_note(text), None
    ok = lambda ids: {i for i in ids if isinstance(i, int) and 0 <= i < len(lines) and lines[i].strip()}  # noqa: E731
    heads = {i: "section" for i in ok(r["section_lines"])}
    heads.update({i: "problem" for i in ok(r["problem_lines"]) if i not in heads})
    return split_note(text, heads), heads


def anchors(sents, organ):
    """S1 어휘 단계: 장기 용어가 있는 문장을 재현율 우선으로 모으고, 진단·경과 섹션을 앞에 둔다."""
    hits = [s for s in sents if re.search(ORGAN_TERMS[organ], s["text"] + " " + s["section"], re.I)]
    rank = lambda s: next((i for i, p in enumerate(SECTION_PRIORITY) if p in s["section"]), len(SECTION_PRIORITY))
    return sorted(sorted(hits, key=rank)[:MAX_ANCHORS], key=lambda s: s["id"])


def render(sents):
    return "\n".join(f"[{s['id']}] ({s['section']}) {s['text']}" for s in sents)


def s1_prompt(organ, sents):
    return (f"You are a physician reviewing a chart. Below are sentences from one discharge summary that may concern {organ} function.\n"
            f"{render(sents)}\n"
            f"Decide whether the note documents acute {organ} dysfunction during this admission (acute), only chronic disease (chronic_only), "
            "states it was absent (none), or does not mention it (not_mentioned). List the ids of sentences that describe the problem. "
            "Use only ids shown. Return JSON.")


def s3_prompt(organ, cand, sents):
    return (f"You are a physician reviewing a chart. Use ONLY the sentences below. Do not assume anything that is not written.\n{render(sents)}\n"
            f"Question: does this note connect {organ} dysfunction to this candidate cause: {cand['key']} ({cand['findings']})?\n"
            "Report what is written, as JSON:\n"
            "- direct_link: a single sentence or diagnosis line ties this organ problem to this cause.\n"
            "- hedged: that link uses uncertain language (likely, presumed, felt to be, possible).\n"
            "- temporal: the note places the cause before or at the onset of the organ problem, after it, or unknown.\n"
            "- response_to_treatment: the organ problem improved when this cause was treated (yes), did not (no), or unknown.\n"
            "- support_ids / against_ids: ids of sentences for and against. A statement about the illness overall that does not name this organ is not support.\n"
            "- entity: the specific cause as written, or empty.")


def s4_prompt(organ, cand, feat, sents):
    """LLM 판정 대조군: 규칙과 같은 정의와 근거 문장 원문을 준다."""
    by_id = {s["id"]: s for s in sents}
    support = render([by_id[i] for i in feat["support_ids"]]) or "(none)"
    return (f"You are a physician reviewing a chart. Candidate cause of {organ} dysfunction: {cand['key']} ({cand['findings']}).\n"
            f"Sentences cited as support:\n{support}\nOther features found: {json.dumps({k: feat[k] for k in ('hedged', 'temporal', 'response_to_treatment', 'entity')})}\n"
            "Classify how the note documents this candidate as the cause of this organ problem:\n"
            "explicit = a sentence or diagnosis line states it; hedged = the same with uncertain language; "
            "implied = not stated, but the course makes it clear (e.g. the organ problem resolves when this cause is treated); "
            "undocumented = none of the above, including when no sentence supports it. Return JSON.")


def valid_ids(ids, allowed):
    return [i for i in ids if isinstance(i, int) and i in allowed]


def evidence_for(sents, organ, anchor_sents, cand, cfg):
    if not cfg.use_anchors:
        return sents
    cue = [s for s in sents if cand["cue"] and re.search(cand["cue"], s["text"], re.I)]
    # 문맥: 앵커 바로 다음 문장도 보여 준다(원인이 다음 문장에 적히는 경우)
    nxt = [sents[s["id"] + 1] for s in anchor_sents if cfg.use_context and s["id"] + 1 < len(sents)]
    merged = {s["id"]: s for s in anchor_sents + cue + nxt}
    return [merged[i] for i in sorted(merged)]


def decide(feat, has_competitor):
    """S4: 특징값에서 기록 상태를 정한다. S5가 경과 문장을 확인했으면(course) 그것으로 암시를 정한다."""
    if not feat["support_ids"]:
        return "undocumented"
    if feat["direct_link"]:
        return "hedged" if feat["hedged"] else "explicit"
    if "course" in feat:
        return "implied" if feat["course"] and feat["temporal"] != "after" else "undocumented"
    if feat["temporal"] == "before_or_at_onset" and (feat["response_to_treatment"] == "yes" or not has_competitor):
        return "implied"
    return "undocumented"


ANAPHOR = re.compile(r"^\W*(this|these|it|which|the latter)\b", re.I)
# 문맥 연결(use_context): "The deterioration was attributed to ..."처럼 장기를 다시 말하지 않는 지시 명사구도 앞 문장을 잇는다
ANAPHOR_NP = re.compile(r"^\W*(?:this|these|that|such|the)\s+(?!patient\b|pt\b|family\b)[a-z]+", re.I)


def mentions_organ(i, by_id, organ, strip=None, context=False):
    """문장 i가 이 장기 문제를 말하는가. "This was ..."처럼 대명사로 시작하면 바로 앞 문장의 장기 언급을 잇는다.
    context면 지시 명사구("The deterioration ...")로 시작해도 잇는다.
    strip을 주면 원인 표현을 지운 뒤에 본다("pulmonary embolism"의 pulmonary는 장기 언급이 아니다)."""
    def has(t):
        return bool(re.search(ORGAN_TERMS[organ], re.sub(strip, " ", t, flags=re.I) if strip else t, re.I))
    t = by_id[i]["text"]
    lead = ANAPHOR.match(t) or (context and ANAPHOR_NP.match(t) and not has(t))
    # 문제 목록 줄("Hypotension: likely due to sepsis")은 S0에서 머리글이 섹션 이름으로 떨어지므로 섹션 이름도 본다
    return (has(t) or has(by_id[i]["section"])
            or (bool(lead) and i - 1 in by_id and has(by_id[i - 1]["text"])))


def organ_anchored(ids, sents, organ, context=False):
    by_id = {s["id"]: s for s in sents}
    return [i for i in ids if mentions_organ(i, by_id, organ, context=context)]


def cause_pattern(cand, entity):
    """이 후보의 원인이 문장에 적혔는지 볼 단어. OTHER는 LLM이 적은 원인명의 단어를 쓴다."""
    if cand["cause_type"] == "infection":
        return INFECTION_ANY
    if cand["key"] in ("other", FREE_CANDIDATE["key"]):
        words = [re.escape(w) for w in re.findall(r"[a-z]{4,}", entity.lower())]
        return "|".join(words) or None
    return cand["cue"] or None


CAUSAL = (r"secondary to|due to|caused by|attribut|result(?:ed|ing)? (?:of|from)|in the setting of|associated with|related to|"
          r"induced|because of|\bfrom\b|combination of|(?:felt|thought|believed|determined|presumed|considered) to (?:be|reflect)|"
          r"(?:most |was )likely|consistent with")


def s5_filter(organ, cand, feat, sents, cfg):
    """S5: 장기 언급 없는 입원 단위 진술은 근거에서 빼고(앵커링 차단), 호환되지 않는 원인은 버린다.
    OTHER가 목록에 있는 원인을 다시 집으면 버린다. 직접 연결은 한 문장이 장기 문제와 원인을 인과 표현이나
    짧은 진단명으로 묶을 때만, 경과(course)는 한 문장에 장기 문제와 이 원인 또는 그 치료가 함께 나올 때만 인정한다."""
    if not cfg.use_s5:
        return feat
    if cand["cause_type"] not in ALLOWED_TYPES[organ]:
        return dict(feat, support_ids=[])
    if cand["key"] == "other" and re.search(listed_cue(organ), feat["entity"], re.I):
        return dict(feat, support_ids=[])
    support = organ_anchored(feat["support_ids"], sents, organ, cfg.use_context)
    pat, by_id = cause_pattern(cand, feat["entity"]), {s["id"]: s for s in sents}
    treat = TREATMENT.get(cand["key"]) or None
    linked, course = False, False
    for i in support:
        t = by_id[i]["text"]
        has_cause = bool(pat) and bool(re.search(pat, t, re.I)) and mentions_organ(i, by_id, organ, strip=pat, context=cfg.use_context)
        if has_cause and (re.search(CAUSAL, t, re.I) or len(t.split()) <= 6):
            linked = True
        if has_cause or (treat and re.search(treat, t, re.I)):
            course = True
    return dict(feat, support_ids=support, direct_link=feat["direct_link"] and linked, course=course)


LEVEL_ORDER = {"explicit": 3, "hedged": 2, "implied": 1, "undocumented": 0}
FREE_CANDIDATE = {"key": "any cause stated in the note", "cause_type": "other", "cue": "", "findings": "any cause"}


def combine(results):
    """S5: 같은 수준으로 지지되는 감염과 대안이 있으면 복합으로 묶는다."""
    live = [r for r in results if r["status"] != "undocumented"]
    if not live:
        return "undocumented", None, []
    top = max(LEVEL_ORDER[r["status"]] for r in live)
    best = [r for r in live if LEVEL_ORDER[r["status"]] == top]
    kinds = {"infection" if r["cand"]["cause_type"] == "infection" else "alternative" for r in best}
    cause = "multiple" if len(kinds) == 2 else kinds.pop()
    return best[0]["status"], cause, best


def label_organ(organ, sents, llm, cfg):
    hits = anchors(sents, organ)
    if not hits:
        return empty(organ, "not_mentioned")
    if cfg.use_anchors:
        s1 = llm([s1_prompt(organ, hits)], S1_SCHEMA)[0]
        if s1["dysfunction"] != "acute":
            return empty(organ, s1["dysfunction"])
        keep = set(valid_ids(s1["anchor_ids"], {s["id"] for s in hits}))
        hits = [s for s in hits if s["id"] in keep] or hits
    cands = candidates(organ) if cfg.use_scripts else [FREE_CANDIDATE]
    views = [evidence_for(sents, organ, hits, c, cfg) for c in cands]
    feats = llm([s3_prompt(organ, c, v) for c, v in zip(cands, views)], S3_SCHEMA)
    raws = []
    for v, f in zip(views, feats):
        allowed = {s["id"] for s in v}
        raws.append(dict(f, support_ids=valid_ids(f["support_ids"], allowed), against_ids=valid_ids(f["against_ids"], allowed)))
    return finish(organ, sents, cands, raws, cfg, llm)


def finish(organ, sents, cands, raws, cfg, llm=None):
    """S3 이후(S5 걸러내기, S4 판정, 결합). 저장된 trace로 규칙만 바꿔 다시 판정할 때도 이 함수를 쓴다."""
    # S2 제거 조건: 자유 후보의 유형은 LLM이 적은 원인명으로 정한다(감염 단어가 있으면 감염, 아니면 대안)
    cands = [dict(c, cause_type="infection" if re.search(INFECTION_ANY, f["entity"], re.I) else "other")
             if c["key"] == FREE_CANDIDATE["key"] else c for c, f in zip(cands, raws)]
    results = [{"cand": c, "raw": f, "feat": s5_filter(organ, c, f, sents, cfg)} for c, f in zip(cands, raws)]
    supported = [r for r in results if r["feat"]["support_ids"]]
    for r in results:
        if cfg.llm_status:
            r["status"] = llm([s4_prompt(organ, r["cand"], r["feat"], sents)], S4_SCHEMA)[0]["status"]
        else:
            r["status"] = decide(r["feat"], any(x is not r for x in supported))
    status, cause, best = combine(results)
    return {"dysfunction": "acute", "status": status,
            "documented_cause": cause if status in ("explicit", "hedged") else "not_stated",
            "inferable_cause": cause if cause else "none",
            "cause_entity": "; ".join(r["feat"]["entity"] for r in best if r["feat"]["entity"]),
            "cause_type": "; ".join(sorted({r["cand"]["cause_type"] for r in best})),
            "evidence_sentence_ids": sorted({i for r in best for i in r["feat"]["support_ids"]}),
            # 규칙(S4·S5)만 바꿔 다시 채점할 수 있게 후보별 S3 원본 특징값을 남긴다
            "trace": [{"key": r["cand"]["key"], "s3": r["raw"]} for r in results]}


def empty(organ, dysfunction):
    return {"dysfunction": dysfunction, "status": "not_applicable", "documented_cause": "not_applicable",
            "inferable_cause": "not_applicable", "cause_entity": "", "cause_type": "", "evidence_sentence_ids": []}


# S6 입원 단위 감염: 장기에 묶이지 않고 입원 전체 수준에만 적힌 감염("Discharge diagnosis: pneumonia")을 따로 낸다.
# 장기 단위 라벨은 그대로 두고, 입원 단위 판정(의사 판정과 같은 단위)에만 쓴다.
MAX_S6 = 30
S6_SCHEMA = {"type": "object", "required": ["infection", "antimicrobials", "alternative_explanation", "support_ids", "entity"],
             "properties": {"infection": {"enum": ["confirmed", "suspected", "ruled_out", "history_only", "not_mentioned"]},
                            "antimicrobials": {"enum": RESPONSE},
                            "alternative_explanation": {"type": "boolean"},
                            "support_ids": {"type": "array", "items": {"type": "integer"}}, "entity": {"type": "string"}}}
NEGATED = (r"\bno (?:evidence|signs?) of|\bnegative for|ruled out|rule out|\br/o\b|without (?:evidence of )?|"
           r"\bnot (?:felt|thought|consistent)|unlikely|low suspicion|history of|\bh/o\b|prophyla")
SYSTEMIC = r"sepsis|septic|bacter[ae]+mia|fungemia"


def s6_sentences(sents):
    """감염 단어나 항균제가 나오는 문장. 진단·경과 섹션을 앞에 둔다."""
    pat = INFECTION_ANY + "|" + TREATMENT["infection"]
    hits = [s for s in sents if re.search(pat, s["text"] + " " + s["section"], re.I)]
    rank = lambda s: next((i for i, p in enumerate(SECTION_PRIORITY) if p in s["section"]), len(SECTION_PRIORITY))
    return sorted(sorted(hits, key=rank)[:MAX_S6], key=lambda s: s["id"])


def s6_prompt(sents):
    return (f"You are a physician reviewing a chart. Use ONLY the sentences below from one discharge summary.\n{render(sents)}\n"
            "Question: does the note document an active infection during this admission? Report what is written, as JSON:\n"
            "- infection: confirmed (stated as a diagnosis), suspected (presumed, likely, treated as possible infection), "
            "ruled_out (considered and excluded), history_only (past infection only), or not_mentioned.\n"
            "- antimicrobials: antibiotics or antifungals were given to treat infection during this admission (yes), "
            "explicitly not given or stopped because infection was excluded (no), or unknown.\n"
            "- alternative_explanation: the note attributes the acute illness to a non-infectious cause instead of infection.\n"
            "- support_ids: ids of sentences that state the infection or its treatment.\n"
            "- entity: the infection as written, or empty.")


def s6_finish(sents, raw):
    """S6 규칙: 감염 단어가 부정 없이 적힌 근거 문장이 있어야 기록된 감염이다.
    추론 가능한 감염은 여기에 더해, 감염이 배제되지 않았고 다른 설명이 없는데 항균제 치료 문장이 있는 경우다."""
    if raw is None:
        return {"documented": "not_stated", "inferable": "none", "sepsis": "none"}
    by_id = {s["id"]: s for s in sents}
    support = valid_ids(raw["support_ids"], set(by_id))
    stated = [i for i in support if re.search(INFECTION_ANY, by_id[i]["text"] + " " + by_id[i]["section"], re.I)
              and not re.search(NEGATED, by_id[i]["text"], re.I)]
    treated = [i for i in support if re.search(TREATMENT["infection"], by_id[i]["text"], re.I)]
    documented = raw["infection"] in ("confirmed", "suspected") and bool(stated)
    level = ("explicit" if raw["infection"] == "confirmed" else "hedged") if documented else "undocumented"
    inferable = documented or (raw["infection"] not in ("ruled_out", "history_only") and raw["antimicrobials"] == "yes"
                               and bool(treated) and not raw["alternative_explanation"])
    # 감염이 있었다는 것과 급성 악화의 원인이라는 것은 다르다. "sepsis"는 정의상 감염에 의한 장기 부전이므로
    # 부정 없이 적힌 전신 감염 표현만 입원 단위 귀속으로 본다(조정 절반 진단에서 정함, 2026-11-10)
    systemic = inferable and any(re.search(SYSTEMIC, by_id[i]["text"] + " " + by_id[i]["section"], re.I) for i in stated)
    return {"documented": "infection" if documented else "not_stated", "status": level,
            "inferable": "infection" if inferable else "none", "sepsis": "infection" if systemic else "none", "entity": raw["entity"],
            "evidence_sentence_ids": sorted(set(stated + treated)), "trace": raw}


def label_admission(sents, llm):
    hits = s6_sentences(sents)
    return s6_finish(sents, llm([s6_prompt(hits)], S6_SCHEMA)[0] if hits else None)


def label_note(text, llm, cfg=None):
    cfg = cfg or Config()
    sents = split_note(text)
    organ_sents, heads = s0_agent(text, llm) if cfg.use_s0_agent else (sents, None)
    out = {"organs": {o: label_organ(o, organ_sents, llm, cfg) for o in ORGANS}, "admission": label_admission(sents, llm)}
    if cfg.use_s3b:
        from s3b import infer_organs  # s3b가 pipeline을 가져오므로 여기서 부른다
        infer_organs(out["organs"], organ_sents, llm)
    if cfg.use_s0_agent:  # 장기 라벨의 문장 번호는 S0 분할 기준이다. 같은 분할을 다시 만들 수 있게 머리글 줄 번호를 남긴다
        out["s0_headings"] = {str(k): v for k, v in sorted(heads.items())} if heads is not None else None
    return out


class VllmBackend:
    """오프라인 어댑터. 실행해 본 적 없고 guided_options_request는 최신 vLLM에 없다. 실제 실행은 run_labeler.py(서버 방식)를 쓴다."""

    def __init__(self, model, quant=None, max_tokens=800, seed=0):
        from vllm import LLM, SamplingParams
        self.llm = LLM(model=model, quantization=quant, max_model_len=8192, gpu_memory_utilization=0.90, trust_remote_code=True)
        self.params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=seed)

    def __call__(self, prompts, schema):
        import json
        outs = self.llm.chat([[{"role": "user", "content": p}] for p in prompts], self.params,
                             guided_options_request={"guided_json": schema})
        return [json.loads(o.outputs[0].text) for o in outs]
