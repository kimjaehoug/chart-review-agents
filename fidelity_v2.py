"""규칙 기반 충실도 검사 v2 (LLM 미사용).

v1(code/fidelity.py)의 문제와 수정
- 감염이 숨겨진 장기는 핵심어가 없어 검사되지 않았다 -> 문장 단위로 장기 용어와 감염·원인 표현이 함께 나오면 실패
- 면제가 사례 단위였다(다른 장기에 비감염 원인이 있으면 전부 면제) -> 다른 장기에 같은 원인을 기록하도록 지시된 경우만 면제
- 교란 단서가 실제로 쓰였는지 확인하지 않았다 -> misleading_used 검사 추가
- 암시 수준인데 장기 문제와 원인을 한 문장에 쓴 경우 -> implied_stated 검사 추가 (파일럿에서 발견)

usage: python fidelity_v2.py --cases data/pilot/cases.jsonl --notes data/pilot/notes.parquet --fails-out fails.txt
"""
import argparse
import json
import re

import pandas as pd

CUE_WORDS = {
    "upper GI bleed": ["gi bleed", "hematemesis", "melena", "variceal", "ulcer"],
    "acute myocardial infarction": ["myocardial infarction", "stemi", "nstemi", "troponin", "cath"],
    "propofol": ["propofol", "overdose", "antihypertensive"],
    "cardiac surgery": ["cabg", "cardiac surgery", "bypass", "valve replacement"],
    "heart failure": ["heart failure", "pulmonary edema", "pulmonary oedema", "bnp"],
    "COPD": ["copd"],
    "pulmonary embolism": ["pulmonary embol", " pe ", "ctpa", "anticoagul"],
    "opioid": ["opioid", "naloxone", "narcan"],
    "volume depletion": ["volume deplet", "dehydrat", "hypovolem"],
    "contrast": ["contrast", "ct angiogram", "cta"],
    "BPH": ["bph", "obstruct", "hydronephrosis", "foley"],
    "haemorrhage": ["hemorrhag", "haemorrhag", "bleed", "transfus"],
    "right heart failure": ["right heart", "congestive hepatopathy", "rv failure"],
    "alcoholic hepatitis": ["alcohol", "etoh"],
    "acetaminophen": ["acetaminophen", "tylenol", "paracetamol"],
    "heparin": ["heparin", "hit "],
    "massive transfusion": ["massive transfusion", "transfus", "mtp"],
    "cirrhosis": ["cirrho"],
    "hepatic encephalopathy": ["hepatic encephalopathy", "ammonia", "lactulose"],
    "stroke": ["stroke", "infarct", "tpa"],
    "sedative": ["sedat", "benzodiazep", "opioid"],
    "hypoglycaemia": ["hypoglyc", "glucose of"],
    "adrenal crisis": ["adrenal", "cortisol", "hydrocortisone"],
    "transfusion-related": ["trali", "transfusion-related", "transfus"],
    "rhabdomyolysis": ["rhabdo", "creatine kinase", " ck "],
    "Budd-Chiari": ["budd", "hepatic vein"],
    "thrombotic thrombocytopenic": ["ttp", "schistocyte", "adamts"],
    "posterior reversible": ["pres", "posterior reversible"],
}
ABSENT_PATTERNS = {
    "cardiovascular": r"hypotens|shock|vasopressor|norepinephrine|pressor",
    "respiratory": r"intubat|respiratory failure|respiratory dysfunction|hypox|\bards\b|mechanical ventilation|bipap|high-flow",
    "renal": r"acute kidney injury|\baki\b|oliguri|dialysis|\bcrrt\b|renal failure|renal dysfunction|renal injury",
    "hepatic": r"hyperbilirubin|jaundice|shock liver|liver injury|transaminitis|hepatic dysfunction",
    "coagulation": r"thrombocytopen|coagulopathy|\bdic\b",
    "neurological": r"altered mental status|\bams\b|confus|encephalopath|delirium|obtund|somnolen|letharg",
}
# P28 ORGAN_TERMS와 같다 (소문자로 비교)
ORGAN_TERMS = {
    "cardiovascular": r"hypotens|shock|vasopress|pressor|norepinephrine|levophed|vasopleg|hemodynamic|haemodynamic|cardiovascular|\bmap\b",
    "respiratory": r"respirat|hypox|intubat|ventilat|oxygen requirement|\bards\b|pulmonary|bipap|hypercapn|dyspn",
    "renal": r"kidney|renal|\baki\b|creatinine|oligur|anuri|dialysis|\bcrrt\b|nephro|uropathy",
    "hepatic": r"liver|hepat|bilirubin|jaundic|transaminas|cholesta",
    "coagulation": r"coagul|thrombocytop|platelet|\binr\b|\bdic\b|\bhit\b",
    "neurological": r"mental status|encephalopath|delirium|confus|obtund|\bgcs\b|letharg|unrespons|stroke|seizure|somnolen|coma\b",
}
INFECTION_WORDS = r"sepsis|septic|pneumonia|bacteremia|bacteraemia|\buti\b|cholangitis|cellulitis|abscess|infect"
# 진단명 하나가 장기 문제와 원인을 함께 말하는 경우. 원인 단어를 지우는 처리와 별도로 잡는다.
COMPOUND_TERMS = {
    "cardiovascular": r"septic shock|cardiogenic shock|hemorrhagic shock|haemorrhagic shock|hypovolemic shock|vasoplegi",
    "respiratory": r"aspiration pneumonitis|cardiogenic pulmonary|trali",
    "renal": r"septic aki|contrast.(?:associated |induced )?nephropathy|cardiorenal|hepatorenal|prerenal",
    "hepatic": r"congestive hepatopathy|shock liver|ischemic hepatitis|ischaemic hepatitis|alcoholic hepatitis|drug.induced liver",
    "coagulation": r"heparin.induced|\bhit\b|\bdic\b|dilutional coagulopathy",
    "neurological": r"hepatic encephalopathy|septic encephalopathy|sepsis.associated encephalopathy|uremic encephalopathy|metabolic encephalopathy",
}
CAUSAL_WORDS = r"secondary to|due to|caused by|attribut|result(?:ed|ing)? (?:of|from)|in the setting of|associated|related to|induced|because of|\bfrom\b"
RULED_OUT = r"ruled out|considered|unlikely|less likely|excluded"
MISLEADING_WORDS = r"coloni[sz]|contaminant|incidental|prior history|history of"
UNDOCUMENTED = ("admission_only", "omitted")


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def cue_words(spec):
    words = []
    if spec.get("true_cause") in ("alternative", "multiple"):
        for key, ws in CUE_WORDS.items():
            if key.lower() in spec["alt_text"].lower():
                words += ws
    return words


def organ_linked(s, organ, words, inf):
    """장기 문제와 원인이 한 문장에 있는가. 원인 표현 자체에 든 장기 용어("pulmonary embolism")는 장기 언급으로 치지 않는다."""
    if re.search(COMPOUND_TERMS[organ], s):
        return True
    cause = [w for w in words if w in s] + (re.findall(INFECTION_WORDS, s) if inf else [])
    if not cause:
        return False
    for w in sorted(set(cause), key=len, reverse=True):
        s = s.replace(w, " ")
    return bool(re.search(ORGAN_TERMS[organ], s))


def same_cause_stated(case, organ):
    """다른 장기에 같은 대안 원인을 기록하도록 지시했는가."""
    target = case["organs"][organ].get("alt_text")
    return bool(target) and any(o != organ and v.get("alt_text") == target and v["level"] in ("explicit", "hedged", "implied")
                                for o, v in case["organs"].items())


def check_case(cid, case, text):
    low = text.lower()
    sents = sentences(low)
    rows = []
    for o, v in case["organs"].items():
        if v["level"] == "not_applicable":
            m = re.search(ABSENT_PATTERNS[o], low)
            rows.append((cid, o, "absent_mentioned", m.group(0) if m else "", False))
            continue
        if v["level"] in UNDOCUMENTED:
            words = cue_words(v)
            linked = [s for s in sents if organ_linked(s, o, words, True)]
            rows.append((cid, o, "undocumented_linked", linked[0][:120] if linked else "", False))
            hits = [w for w in words if w in low]
            rows.append((cid, o, "hidden_cue_leaked", ",".join(hits), same_cause_stated(case, o)))
        if v["level"] == "implied":
            # 암시 수준은 원인을 장기 문제와 같은 문장에 쓰면 안 된다 (예: 진단 목록의 "Congestive hepatopathy")
            # 경과 서술("감염 치료 뒤 혈소판 회복")은 지시대로이므로, 인과 연결어가 있거나 짧은 진단명 줄일 때만 실패
            inf = v["true_cause"] in ("infection", "multiple")
            # 지시된 경쟁 원인을 배제하는 문장("X was considered and ruled out")도 지시대로이므로 뺀다
            stated = [s for s in sents if organ_linked(s, o, cue_words(v), inf)
                      and (re.search(CAUSAL_WORDS, s) or len(s.split()) <= 6 or re.search(COMPOUND_TERMS[o], s))
                      and not (v.get("competing") and re.search(RULED_OUT, s))]
            rows.append((cid, o, "implied_stated", stated[0][:120] if stated else "", False))
        if v.get("misleading_cue"):
            used = re.search(MISLEADING_WORDS, low)
            rows.append((cid, o, "misleading_missing", "" if used else "no incidental finding", False))
    return rows


def check(cases, notes):
    rows = []
    for cid, c in cases.items():
        if cid in notes.index:
            rows += check_case(cid, c, notes[cid])
    d = pd.DataFrame(rows, columns=["case_id", "organ", "check", "hits", "excused"])
    d["fail"] = (d.hits.str.len() > 0) & ~d.excused
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--notes", required=True)
    ap.add_argument("--fails-out", default=None)
    args = ap.parse_args()
    cases = {c["case_id"]: c for c in map(json.loads, open(args.cases))}
    notes = pd.read_parquet(args.notes).set_index("hadm_id").text
    d = check(cases, notes)
    print(d.groupby("check").agg(fail=("fail", "sum"), excused=("excused", "sum"), size=("fail", "size")).to_string())
    fails = sorted(d[d.fail].case_id.unique())
    print(f"cases={len(notes)} failing cases={len(fails)}")
    d.to_csv(args.notes.replace(".parquet", "_fidelity.csv"), index=False)
    if args.fails_out:
        open(args.fails_out, "w").write("\n".join(map(str, fails)))


if __name__ == "__main__":
    main()
