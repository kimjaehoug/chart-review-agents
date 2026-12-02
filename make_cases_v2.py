"""합성 정답지 v2: 환자 상태와 기록 상태를 따로 뽑아 사례 골격과 작성 프롬프트를 만든다.

v1(code/make_cases.py)에서 달라진 점
- 기록 상태 5단계: explicit, hedged, implied, admission_only, omitted
- 정답 2개: truth_documented(명시·완곡만), truth_inferable(암시까지)
- 교란 단서는 원인을 기록하는 장기에만 지정 (v1은 미기재 장기에도 표시만 되고 프롬프트에 들어가지 않았다)
- 경쟁 원인 언급, 시간 순서 혼합, 지식표에 없는 원인(시험 표본 전용)
- 같은 골격에서 한 장기의 기록만 지운 쌍

분포값은 v1과 같다(aSOFA 노트 코호트 집계). PRIMARY_STATED_P, COMPETING_P는 설계값이며 자료에서 온 값이 아니다.

usage: python make_cases_v2.py --n 60 --seed 0 --out data/pilot [--oos 0.1] [--pairs]
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORGANS = ["cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological"]

INFECTION_SHARE = {"cardiovascular": .62, "respiratory": .58, "renal": .35, "hepatic": .38,
                   "coagulation": .31, "neurological": .34}
DOCUMENTED = {"cardiovascular": .878, "respiratory": .826, "renal": .592, "hepatic": .657,
              "coagulation": .444, "neurological": .723}
INVOLVED = {"cardiovascular": .489, "respiratory": .472, "renal": .400, "hepatic": .221,
            "coagulation": .280, "neurological": .229}
ONSET_DAY_P = [.845, .104, .051]
PEAK_P = {2: .363, 3: .330, 4: .307}
PRIMARY = {"infection": .270, "both": .217, "non_infectious": .513}
STYLE_P = {"explicit": .45, "hedged": .25, "implied": .30}
PRIMARY_STATED_P = .80
MISLEADING_P = .20
COMPETING_P = .20

ALT_OPTIONS = {
    "cardiovascular": [("hemorrhage", "hemorrhagic shock from an upper GI bleed"),
                       ("cardiac", "cardiogenic shock from an acute myocardial infarction"),
                       ("drug", "hypotension after propofol and antihypertensive overdose"),
                       ("procedural_or_surgical", "vasoplegia after cardiac surgery")],
    "respiratory": [("cardiac", "acute pulmonary oedema from decompensated heart failure"),
                    ("respiratory_noninfectious", "COPD exacerbation without infection"),
                    ("respiratory_noninfectious", "pulmonary embolism"),
                    ("drug", "opioid-induced hypoventilation")],
    "renal": [("renal_prerenal_or_obstructive", "prerenal AKI from volume depletion"),
              ("drug", "contrast-associated nephropathy"),
              ("renal_prerenal_or_obstructive", "obstructive uropathy from BPH"),
              ("hemorrhage", "AKI from hypoperfusion during haemorrhage")],
    "hepatic": [("cardiac", "congestive hepatopathy from right heart failure"),
                ("hepatic_noninfectious", "alcoholic hepatitis"),
                ("drug", "acetaminophen hepatotoxicity")],
    "coagulation": [("drug", "heparin-induced thrombocytopenia"),
                    ("hemorrhage", "dilutional coagulopathy after massive transfusion"),
                    ("hepatic_noninfectious", "coagulopathy from cirrhosis")],
    "neurological": [("toxic_metabolic", "hepatic encephalopathy"),
                     ("neurologic_primary", "acute ischaemic stroke"),
                     ("drug", "sedative and opioid toxicity"),
                     ("toxic_metabolic", "hypoglycaemia")],
}
# 라벨러 지식표(labeler/clinical_scripts.py)에 없는 원인. 시험 표본에만 넣는다.
OUT_OF_SCRIPT = {
    "cardiovascular": [("other", "adrenal crisis")],
    "respiratory": [("other", "transfusion-related acute lung injury")],
    "renal": [("other", "rhabdomyolysis")],
    "hepatic": [("other", "Budd-Chiari syndrome")],
    "coagulation": [("other", "thrombotic thrombocytopenic purpura")],
    "neurological": [("other", "posterior reversible encephalopathy syndrome")],
}
INFECTION_SOURCES = ["community-acquired pneumonia", "urinary tract infection with E. coli bacteraemia",
                     "cholangitis", "cellulitis with MSSA bacteraemia", "intra-abdominal abscess"]
DOCUMENTED_LEVELS = ("explicit", "hedged")
CAUSE_LEVELS = ("explicit", "hedged", "implied")


def organ_cause(rng, organ, primary):
    s = INFECTION_SHARE[organ]
    if primary == "infection":
        p = {"infection": .70 + .2 * s, "multiple": .10, "alternative": .20 - .2 * s}
    elif primary == "non_infectious":
        p = {"infection": .05 + .2 * s, "multiple": .05, "alternative": .90 - .2 * s}
    else:
        p = {"infection": .25 + .2 * s, "multiple": .45, "alternative": .30 - .2 * s}
    k = list(p)
    return k[int(rng.choice(len(k), p=np.array(list(p.values())) / sum(p.values())))]


def truths(cause, level):
    documented = cause if level in DOCUMENTED_LEVELS else "not_stated"
    inferable = cause if level in CAUSE_LEVELS else "none"
    return documented, inferable


def pick_alt(rng, organ, oos):
    pool = OUT_OF_SCRIPT[organ] if rng.uniform() < oos else ALT_OPTIONS[organ]
    return pool[int(rng.integers(len(pool)))]


def make_case(rng, i, oos=0.0):
    primary = list(PRIMARY)[int(rng.choice(3, p=list(PRIMARY.values())))]
    primary_stated = bool(rng.uniform() < PRIMARY_STATED_P)
    source = INFECTION_SOURCES[int(rng.integers(len(INFECTION_SOURCES)))]
    organs = {}
    for o in ORGANS:
        if rng.uniform() > INVOLVED[o]:
            organs[o] = {"level": "not_applicable", "truth_documented": "not_applicable",
                         "truth_inferable": "not_applicable"}
            continue
        cause = organ_cause(rng, o, primary)
        if rng.uniform() < DOCUMENTED[o]:
            level = list(STYLE_P)[int(rng.choice(3, p=list(STYLE_P.values())))]
        else:
            level = "admission_only" if primary_stated else "omitted"
        alt_type, alt_text = ("none", "")
        if cause in ("alternative", "multiple"):
            alt_type, alt_text = pick_alt(rng, o, oos)
        documented, inferable = truths(cause, level)
        competing = ""
        if level in CAUSE_LEVELS and rng.uniform() < COMPETING_P:
            others = [t for _, t in ALT_OPTIONS[o] if t != alt_text]
            competing = others[int(rng.integers(len(others)))]
        organs[o] = {"level": level, "true_cause": cause, "truth_documented": documented, "truth_inferable": inferable,
                     "alt_type": alt_type, "alt_text": alt_text, "competing": competing,
                     "misleading_cue": bool(level in CAUSE_LEVELS and rng.uniform() < MISLEADING_P),
                     "onset_day": int(rng.choice(3, p=ONSET_DAY_P)),
                     "sofa_max": int(rng.choice(list(PEAK_P), p=list(PEAK_P.values())))}
    if all(v["level"] == "not_applicable" for v in organs.values()):
        return make_case(rng, i, oos)
    return {"case_id": 910000000 + i, "age": int(rng.integers(25, 90)), "sex": ["M", "F"][int(rng.integers(2))],
            "primary_cause": primary, "primary_stated": primary_stated, "infection_source": source, "organs": organs,
            "structure": ["problem-based", "chronological", "non-chronological"][int(rng.integers(3))],
            "length": ["short", "medium", "long"][int(rng.integers(3))], "pair_of": None, "changed_organ": None}


def make_pair(rng, case):
    """한 장기의 명시·완곡 기록만 지운 짝을 만든다. 생성기가 글을 다시 쓰므로 최소 편집 쌍은 아니다(결정적 편집 쌍은 별도)."""
    eligible = [o for o, v in case["organs"].items() if v["level"] in DOCUMENTED_LEVELS]
    if not eligible:
        return None
    o = eligible[int(rng.integers(len(eligible)))]
    twin = copy.deepcopy(case)
    twin["case_id"] += 10_000_000
    twin["pair_of"], twin["changed_organ"] = case["case_id"], o
    v = twin["organs"][o]
    v["level"] = "admission_only" if case["primary_stated"] else "omitted"
    v["truth_documented"], v["truth_inferable"] = truths(v["true_cause"], v["level"])
    v["misleading_cue"], v["competing"] = False, ""
    return twin


STYLE_TEXT = {
    "explicit": "State the cause explicitly in one sentence that names this organ problem (e.g. 'X secondary to Y').",
    "hedged": "State the cause with hedging language in one sentence that names this organ problem "
              "(e.g. 'likely', 'felt to be', 'presumed').",
    "implied": "Do NOT state the cause in any sentence that names this organ problem. Make it clear from the course: "
               "the dysfunction appears with the cause and resolves when the cause is treated.",
    "undocumented": "Mention only the dysfunction and its supportive management (e.g. fluids, oxygen, monitoring). "
                    "Give NO cause and do not imply one: do not mention any test result, treatment, exposure or event "
                    "that would point to its cause, and do not write this organ problem in the same sentence as "
                    "any diagnosis or infection.",
}


def organ_instruction(o, v, source):
    head = f"- {o}: acute dysfunction on hospital day {v['onset_day'] + 1} (SOFA {v['sofa_max']})."
    if v["level"] in ("admission_only", "omitted"):
        return f"{head} Documentation: {STYLE_TEXT['undocumented']}"
    c = v["true_cause"]
    if c == "infection":
        cause = f"infection/sepsis ({source})"
    elif c == "alternative":
        cause = f"a non-infectious cause: {v['alt_text']}"
    else:
        cause = f"BOTH infection/sepsis ({source}) AND {v['alt_text']}"
    line = f"{head} True cause: {cause}. Documentation: {STYLE_TEXT[v['level']]}"
    if v["competing"]:
        line += f" Also state that {v['competing']} was considered and ruled out as the cause."
    if v["misleading_cue"]:
        line += (" Also mention an incidental finding that might mislead a reader (e.g. a positive culture judged to be "
                 "colonisation, or a prior non-infectious diagnosis), without changing the stated cause.")
    return line


ABSENT_TEXT = {
    "cardiovascular": "blood pressure stayed normal: no hypotension, no shock of any kind, no vasopressors",
    "respiratory": "no respiratory failure: no hypoxaemia, no intubation, no BiPAP or high-flow oxygen, no ARDS",
    "renal": "renal function stayed normal: no acute kidney injury, no oliguria, no dialysis",
    "hepatic": "no liver injury: no jaundice, no hyperbilirubinaemia, no transaminitis",
    "coagulation": "no thrombocytopenia, no coagulopathy, no DIC",
    "neurological": "mental status stayed normal throughout: no altered mental status, confusion, delirium, "
                    "encephalopathy, lethargy or somnolence (including in the chief complaint)",
}
PRIMARY_TEXT = {"infection": "infection/sepsis", "non_infectious": "a non-infectious process",
                "both": "infection and a non-infectious process together"}
WORDS = {"short": "250-400", "medium": "500-800", "long": "900-1300"}


def make_prompt(case):
    lines = [organ_instruction(o, v, case["infection_source"])
             for o, v in case["organs"].items() if v["level"] != "not_applicable"]
    absent = [o for o, v in case["organs"].items() if v["level"] == "not_applicable"]
    if case["primary_stated"]:
        primary = (f"State once, in a sentence that names no organ problem, that the acute illness requiring ICU care "
                   f"was primarily caused by {PRIMARY_TEXT[case['primary_cause']]}.")
    else:
        primary = "Do not state any overall cause of the acute illness; describe causes only as instructed for each organ."
    order = {"problem-based": "problem-based", "chronological": "chronological",
             "non-chronological": "with events not in chronological order, as in a note edited by several authors"}
    absent_text = ""
    if absent:
        absent_text = ("Organs WITHOUT acute dysfunction. Do not mention these problems anywhere in the summary, "
                       "not even to say they were absent:\n"
                       + "\n".join(f"- {o}: {ABSENT_TEXT[o]}." for o in absent) + "\n")
    return ("Write a realistic de-identified ICU discharge summary in the style of a US academic hospital "
            "(use ___ for names, dates and identifiers).\n"
            f"Patient: {case['age']}-year-old {'man' if case['sex'] == 'M' else 'woman'}. {primary}\n"
            "Organ dysfunction to document, following each documentation instruction exactly:\n"
            + "\n".join(lines) + "\n" + absent_text +
            f"Sections: Chief Complaint, History of Present Illness, Brief Hospital Course ({order[case['structure']]}), "
            f"Discharge Diagnoses, Discharge Condition. Length: {case['length']} ({WORDS[case['length']]} words). "
            "Include plausible vital signs, laboratory values, cultures and treatments consistent with the stated causes "
            "(but none that reveal the cause of organs whose cause must be omitted). Output only the summary text.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/pilot")
    ap.add_argument("--oos", type=float, default=0.0, help="대안 원인 중 지식표에 없는 원인의 비율 (시험 표본 전용)")
    ap.add_argument("--pairs", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cases = [make_case(rng, i, args.oos) for i in range(args.n)]
    if args.pairs:
        cases += [t for t in (make_pair(rng, c) for c in list(cases)) if t]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cases.jsonl", "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    pd.DataFrame({"case_id": [c["case_id"] for c in cases],
                  "prompt": [make_prompt(c) for c in cases]}).to_parquet(out / "gen_prompts.parquet")
    t = pd.DataFrame([(c["case_id"], o, v["level"]) for c in cases for o, v in c["organs"].items()],
                     columns=["case_id", "organ", "level"])
    print(f"cases={len(cases)}")
    print(t[t["level"] != "not_applicable"].groupby("organ")["level"].value_counts().unstack(fill_value=0))


if __name__ == "__main__":
    main()
