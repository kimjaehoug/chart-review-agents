"""한글 용어 확장판 실행기(한림 외부 검증의 보조 분석). 동결된 pipeline.py와 clinical_scripts.py는 그대로 두고,
어휘 정규식에 한글 의학 용어를 덧붙인 뒤 run_labeler.main()을 그대로 부른다.

용어는 일반 임상 지식으로 정했고 한림 노트를 보고 고르지 않았다(2026-11-11, 한림 자료 이전 전에 작성·동결).
usage: python labeler/run_labeler_ko.py (run_labeler.py와 같은 인자)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clinical_scripts as cs  # noqa: E402
import pipeline as pl  # noqa: E402
import run_labeler  # noqa: E402

ORGAN_KO = {
    "cardiovascular": "저혈압|쇼크|승압제|혈압 ?저하|노르에피네프린|혈역학",
    "respiratory": "호흡부전|호흡 ?곤란|저산소|기관 ?삽관|인공호흡|산소 ?요구|고유량|호흡",
    "renal": "신부전|신기능|급성 ?신손상|신장|크레아티닌|핍뇨|무뇨|투석|신대체",
    "hepatic": "간부전|간기능|간손상|황달|빌리루빈|간수치|간염",
    "coagulation": "혈소판|응고|파종성 ?혈관 ?내 ?응고|출혈 ?경향",
    "neurological": "의식 ?저하|의식 ?변화|섬망|혼돈|기면|혼수|뇌병증|경련|뇌졸중|반의식|무의식",
}
INFECTION_KO = "패혈|감염|폐렴|균혈증|진균혈증|농양|봉와직염|요로 ?감염|신우신염|담관염|뇌수막염|결핵|코로나"
SYSTEMIC_KO = "패혈|균혈증|진균혈증"
TREATMENT_KO = "항생제|항균제|항진균제|배농"
NEGATED_KO = "의증 ?배제|배제됨|아님|없음|과거력|기왕력|예방적"
CAUSAL_KO = "으로 인한|로 인한|에 의한|때문|로 생각|으로 생각|로 판단|으로 판단|이차성|동반된"


def extend(pattern, extra):
    return f"{pattern}|{extra}" if pattern else extra


def patch():
    for organ, extra in ORGAN_KO.items():
        pl.ORGAN_TERMS[organ] = extend(pl.ORGAN_TERMS[organ], extra)
    for organ in cs.INFECTION:
        cs.INFECTION[organ]["cue"] = extend(cs.INFECTION[organ]["cue"], INFECTION_KO)
    cs.INFECTION_ANY = extend(cs.INFECTION_ANY, INFECTION_KO)
    pl.INFECTION_ANY = cs.INFECTION_ANY
    cs.TREATMENT["infection"] = extend(cs.TREATMENT["infection"], TREATMENT_KO)
    pl.SYSTEMIC = extend(pl.SYSTEMIC, SYSTEMIC_KO)
    pl.NEGATED = extend(pl.NEGATED, NEGATED_KO)
    pl.CAUSAL = extend(pl.CAUSAL, CAUSAL_KO)


if __name__ == "__main__":
    patch()
    run_labeler.main()
