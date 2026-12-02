"""S2 지식표: 장기별 원인 후보의 질환 스크립트.

- 의사 추가 참여가 불가능하므로 진료지침과 리뷰를 출처로 둔다. 서지는 Crossref로 확인했고, 항목 내용은 원문과 대조가 남아 있다.
- 기본값은 넣지 않는다. 노트에 없는 속성은 "unknown"이며 후보 단계에서 긍정으로 바뀌지 않는다.
- 합성 정답지의 OUT_OF_SCRIPT 원인은 여기에 넣지 않는다. 표에 없는 원인은 "other" 슬롯으로 받는다.
"""

SOURCES = {
    "sepsis3": "Singer 2016 JAMA, doi:10.1001/jama.2016.0287",
    "shock": "Vincent & De Backer 2013 NEJM, doi:10.1056/nejmra1208943",
    "ards": "Wick 2024 BMJ, doi:10.1136/bmj-2023-076612",
    "aki": "Kellum 2021 Nat Rev Dis Primers, doi:10.1038/s41572-021-00284-z",
    "alf": "Bernal & Wendon 2013 NEJM, doi:10.1056/nejmra1208937",
    "plt": "Pene 2025 Ann Intensive Care, doi:10.1186/s13613-025-01447-x",
    "dic": "Levi & Scully 2018 Blood, doi:10.1182/blood-2017-10-804096",
    "delirium": "Slooter 2020 Intensive Care Med, doi:10.1007/s00134-019-05907-4",
    "sae": "Gofton & Young 2012 Nat Rev Neurol, doi:10.1038/nrneurol.2012.183",
}


def s(key, cause_type, cue, findings, source):
    return {"key": key, "cause_type": cause_type, "cue": cue, "findings": findings, "source": source}


INFECTION = {
    "cardiovascular": s("infection", "infection", r"sepsis|septic|infect|pneumonia|bacter[ae]+mia|abscess|cholangitis|cellulitis|\buti\b",
                        "distributive shock with a documented infection", "shock"),
    "respiratory": s("infection", "infection", r"sepsis|septic|infect|pneumonia|aspiration|bacter[ae]+mia",
                     "pneumonia or sepsis-related lung injury", "ards"),
    "renal": s("infection", "infection", r"sepsis|septic|infect|bacter[ae]+mia|pyelonephritis|\buti\b",
               "kidney injury attributed to sepsis", "aki"),
    "hepatic": s("infection", "infection", r"sepsis|septic|infect|cholangitis|bacter[ae]+mia|abscess",
                 "cholestasis or liver injury attributed to sepsis", "sepsis3"),
    "coagulation": s("infection", "infection", r"sepsis|septic|infect|bacter[ae]+mia",
                     "sepsis-associated DIC or thrombocytopenia", "dic"),
    "neurological": s("infection", "infection", r"sepsis|septic|infect|meningitis|encephalitis",
                      "sepsis-associated encephalopathy or CNS infection", "sae"),
}

ALTERNATIVES = {
    "cardiovascular": [
        s("hemorrhage", "hemorrhage", r"hemorrhag|haemorrhag|\bbleed|melena|hematemesis", "hypovolaemic shock with blood loss", "shock"),
        s("cardiac", "cardiac", r"cardiogenic|myocardial infarct|\bstemi\b|\bnstemi\b|heart failure|arrhythm", "cardiogenic shock", "shock"),
        s("obstructive", "other", r"tamponade|pulmonary embol|tension pneumo", "obstructive shock", "shock"),
        s("hypovolemia", "other", r"hypovolem|volume deplet|dehydrat", "hypovolaemic shock without bleeding", "shock"),
        s("drug", "drug", r"overdose|medication.induced|propofol|antihypertensive|sedation", "drug-related hypotension", "shock"),
        s("surgical", "procedural_or_surgical", r"post.?operative|cardiac surgery|vasoplegi|\bcabg\b", "vasoplegia after surgery", "shock"),
    ],
    "respiratory": [
        s("cardiac", "cardiac", r"heart failure|pulmonary o?edema|cardiogenic", "cardiogenic pulmonary oedema", "ards"),
        s("copd_asthma", "respiratory_noninfectious", r"\bcopd\b|asthma", "obstructive lung disease exacerbation", "ards"),
        s("embolism", "respiratory_noninfectious", r"pulmonary embol|\bpe\b", "pulmonary embolism", "ards"),
        s("drug", "drug", r"opioid|sedat|overdose|narcotic", "drug-related hypoventilation", "ards"),
    ],
    "renal": [
        s("prerenal", "renal_prerenal_or_obstructive", r"prerenal|pre-renal|hypovolem|volume deplet|dehydrat", "reduced renal perfusion", "aki"),
        s("obstructive", "renal_prerenal_or_obstructive", r"obstruct|hydronephrosis|\bbph\b|retention", "post-renal obstruction", "aki"),
        s("drug", "drug", r"contrast|nephrotox|vancomycin|nsaid|aminoglycoside", "nephrotoxin exposure", "aki"),
        s("hemorrhage", "hemorrhage", r"hemorrhag|haemorrhag|\bbleed", "hypoperfusion from blood loss", "aki"),
        s("cardiac", "cardiac", r"cardiorenal|heart failure|cardiogenic", "cardiorenal syndrome", "aki"),
    ],
    "hepatic": [
        s("cardiac", "cardiac", r"congest|right heart|heart failure|shock liver|ischemic hepatitis", "congestive or ischaemic liver injury", "alf"),
        s("alcohol", "hepatic_noninfectious", r"alcohol|etoh", "alcohol-related hepatitis", "alf"),
        s("cirrhosis", "hepatic_noninfectious", r"cirrho|decompensat", "decompensated chronic liver disease", "alf"),
        s("drug", "drug", r"acetaminophen|tylenol|paracetamol|hepatotox|drug.induced", "drug-induced liver injury", "alf"),
    ],
    "coagulation": [
        s("drug", "drug", r"heparin|\bhit\b|drug.induced", "drug-related thrombocytopenia", "plt"),
        s("hemorrhage", "hemorrhage", r"transfus|dilution|hemorrhag|haemorrhag|\bbleed", "consumption or dilution with blood loss", "plt"),
        s("liver", "hepatic_noninfectious", r"cirrho|liver disease|hypersplen", "coagulopathy of liver disease", "plt"),
        s("malignancy", "other", r"malignan|leuk[ae]+mia|lymphoma|chemotherap", "marrow suppression", "plt"),
    ],
    "neurological": [
        s("metabolic", "toxic_metabolic", r"hepatic encephalopathy|uremi|hypoglyc|hyponatr|ammonia", "toxic-metabolic encephalopathy", "delirium"),
        s("primary", "neurologic_primary", r"stroke|infarct|intracranial|seizure|hemorrhage", "primary brain injury", "delirium"),
        s("drug", "drug", r"sedat|opioid|benzodiazep|overdose|intoxicat|withdrawal", "drug intoxication or withdrawal", "delirium"),
    ],
}

# S5 호환 표. 해당 장기에서 허용되는 유형만 남긴다.
ALLOWED_TYPES = {o: {"infection", "other"} | {a["cause_type"] for a in alts} for o, alts in ALTERNATIVES.items()}


OTHER = s("other", "other", "", "a specific cause stated in the note that is not one of the listed candidates", None)
# S5 경과 검증용: 후보 원인을 치료했다는 단어 (후보 key별, 장기 공통)
TREATMENT = {
    "infection": (r"antibiot|antimicrob|\babx\b|source control|drain|debride|vanc|piperacillin|zosyn|cef[a-z]+|meropenem|unasyn|"
                  r"levofloxacin|levaquin|cipro|azithro|flagyl|metronidazole|doxycycline|bactrim|linezolid|daptomycin|"
                  r"micafungin|fluconazole|cultures? (?:were )?(?:cleared|negative)"),
    "hemorrhage": r"transfus|endoscop|clip|emboli[sz]ation|hemostasis|haemostasis|packed red",
    "cardiac": r"diures|furosemide|lasix|inotrop|dobutamine|milrinone|cath|revasculari[sz]|\bpci\b",
    "obstructive": r"pericardiocentesis|chest tube|thromboly|foley|catheteri[sz]|decompress|nephrostomy",
    "hypovolemia": r"fluid|volume resusc|crystalloid|rehydrat",
    "prerenal": r"fluid|volume resusc|crystalloid|rehydrat",
    "drug": r"discontinu|held|stopp|withdrawn|naloxone|acetylcysteine|\bnac\b|flumazenil|argatroban|cessation",
    "surgical": r"vasopressin|methylene blue",
    "copd_asthma": r"bronchodilat|nebuli[sz]|albuterol|ipratropium|steroid|prednisone|methylprednisolone",
    "embolism": r"anticoag|heparin|thromboly|enoxaparin|apixaban",
    "alcohol": r"abstinen|prednisolone|steroid",
    "cirrhosis": r"lactulose|paracentesis|albumin|vitamin k",
    "liver": r"vitamin k|plasma|\bffp\b",
    "malignancy": r"chemotherap|transfus",
    "metabolic": r"lactulose|rifaximin|dextrose|glucose|dialysis|sodium correct",
    "primary": r"thromboly|\btpa\b|thrombectomy|antiepilep|levetiracetam|neurosurg",
    "other": r"",
}

# S5 연결 검증용: 어느 장기든 감염을 가리키는 단어
# 실제 노트의 약어·감염 진단명 (조정 절반 진단에서 추가, 2026-11-10)
INFECTION_EXTRA = (r"\bpna\b|\bhcap\b|\bvap\b|endocarditis|osteomyelitis|peritonitis|cholecystitis|empyema|c\.? ?diff|"
                   r"pyelo|meningitis|fungemia|candid[ae]|covid|influenza|line infection|fasciitis|bacteri")
INFECTION_ANY = "|".join(sorted({p for v in INFECTION.values() for p in v["cue"].split("|")})) + "|" + INFECTION_EXTRA


def listed_cue(organ):
    """이 장기의 목록 후보(감염 포함)를 가리키는 단어. OTHER가 목록 원인을 다시 집는 것을 막는 데 쓴다."""
    return "|".join([INFECTION_ANY] + [a["cue"] for a in ALTERNATIVES[organ]])


def candidates(organ):
    return [INFECTION[organ]] + ALTERNATIVES[organ] + [OTHER]
