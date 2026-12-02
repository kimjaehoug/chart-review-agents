"""P0 점검: GPU와 환자 자료 없이 골격, 충실도 검사, 라벨러 규칙을 확인한다.

usage: python test_p0.py
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "labeler")]

import fidelity_v2 as fv  # noqa: E402
import make_cases_v2 as mc  # noqa: E402
import pipeline as pl  # noqa: E402
from clinical_scripts import ALTERNATIVES, candidates  # noqa: E402


def test_skeleton():
    rng = np.random.default_rng(1)
    cases = [mc.make_case(rng, i, oos=0.2) for i in range(1000)]
    for c in cases:
        for v in c["organs"].values():
            if v["level"] == "not_applicable":
                continue
            assert (v["truth_documented"] != "not_stated") == (v["level"] in mc.DOCUMENTED_LEVELS)
            assert (v["truth_inferable"] != "none") == (v["level"] in mc.CAUSE_LEVELS)
            if v["misleading_cue"] or v["competing"]:
                assert v["level"] in mc.CAUSE_LEVELS
    pairs = [t for t in (mc.make_pair(rng, c) for c in cases) if t]
    assert pairs
    for t in pairs:
        v = t["organs"][t["changed_organ"]]
        assert v["truth_documented"] == "not_stated" and v["truth_inferable"] == "none"
    return len(cases), len(pairs)


def test_out_of_script_not_in_table():
    table = " ".join(a["cue"] + " " + a["findings"] for alts in ALTERNATIVES.values() for a in alts).lower()
    for o, items in mc.OUT_OF_SCRIPT.items():
        assert candidates(o)[-1]["key"] == "other"
        for _, text in items:
            assert text.lower() not in table, text


def case_with(organ, **spec):
    base = {"level": "not_applicable", "truth_documented": "not_applicable", "truth_inferable": "not_applicable"}
    organs = {o: dict(base) for o in mc.ORGANS}
    organs[organ] = spec
    return {"organs": organs}


def fails(case, text, name):
    return [r for r in fv.check_case(1, case, text) if r[2] == name and r[3] and not r[4]]


def test_fidelity():
    inf = dict(level="omitted", true_cause="infection", alt_text="", misleading_cue=False)
    assert fails(case_with("renal", **inf), "The acute kidney injury was due to sepsis.", "undocumented_linked")
    assert not fails(case_with("renal", **inf), "Sepsis was treated. Creatinine rose then improved.", "undocumented_linked")
    alt = dict(level="omitted", true_cause="alternative", alt_text="contrast-associated nephropathy", misleading_cue=False)
    assert fails(case_with("renal", **alt), "She received contrast. Creatinine rose.", "hidden_cue_leaked")
    c = case_with("renal", **alt)
    c["organs"]["hepatic"] = dict(level="explicit", alt_text="contrast-associated nephropathy", true_cause="alternative", misleading_cue=False)
    assert not fails(c, "She received contrast. Creatinine rose.", "hidden_cue_leaked")
    c["organs"]["hepatic"]["alt_text"] = "alcoholic hepatitis"
    assert fails(c, "She received contrast. Creatinine rose.", "hidden_cue_leaked")


NOTE = """Brief Hospital Course: Patient was admitted with septic shock from pneumonia. She was treated with antibiotics.
Creatinine rose to 3.0 on day 2 and AKI was secondary to contrast nephropathy.
Discharge Diagnoses: Septic shock. Thrombocytopenia."""


S6_RAW = {"infection": "confirmed", "antimicrobials": "yes", "alternative_explanation": False, "support_ids": [0], "entity": "sepsis"}


def fake_llm(prompts, schema, max_tokens=None):
    out = []
    for p in prompts:
        if "section_lines" in schema["properties"]:  # S0 구조 에이전트: 머리글 없음(정규식 분할과 같아야 한다)
            out.append({"section_lines": [], "problem_lines": []})
        elif "alternative_basis" in schema["properties"]:  # S3b: 감염도 대안도 보고하지 않음
            out.append({"infection": "not_mentioned", "infection_site": "not_applicable", "timing": "not_applicable",
                        "response_to_antimicrobials": "unknown", "alternative": "", "alternative_basis": "none",
                        "support_ids": [], "alternative_ids": []})
        elif "dysfunction" in schema["properties"]:
            ids = [int(i) for i in re.findall(r"^\[(\d+)\]", p, re.M)]
            out.append({"dysfunction": "acute", "anchor_ids": ids + [999]})
        elif "status" in schema["properties"]:
            out.append({"status": "undocumented"})
        elif "antimicrobials" in schema["properties"]:
            out.append(S6_RAW)
        else:
            f = {"direct_link": False, "hedged": False, "temporal": "unknown", "response_to_treatment": "unknown",
                 "support_ids": [], "against_ids": [], "entity": ""}
            organ = re.search(r"connect (\w+) dysfunction", p).group(1)
            cand = re.search(r"candidate cause: (\w+)", p).group(1)
            if organ == "renal" and cand == "drug":
                f.update(direct_link=True, support_ids=[2, 999], entity="contrast nephropathy")
            if organ == "renal" and cand == "infection":
                # 입원 단위 진술(0번)만 근거로 든다: S5가 지워야 한다
                f.update(direct_link=True, support_ids=[0], entity="sepsis")
            if organ == "cardiovascular" and cand == "infection":
                f.update(direct_link=True, support_ids=[0], entity="septic shock")
            out.append(f)
    return out


def test_pipeline():
    sents = pl.split_note(NOTE)
    assert sents[0]["section"] == "brief hospital course" and sents[-1]["section"] == "discharge diagnoses"
    r = pl.label_note(NOTE, fake_llm)["organs"]
    assert r["renal"]["status"] == "explicit" and r["renal"]["documented_cause"] == "alternative"
    assert r["renal"]["cause_type"] == "drug" and r["renal"]["evidence_sentence_ids"] == [2]
    assert r["cardiovascular"]["documented_cause"] == "infection"  # septic shock은 장기 용어를 포함한다
    assert r["coagulation"]["documented_cause"] == "not_stated" and r["coagulation"]["inferable_cause"] == "none"
    assert r["hepatic"]["status"] == "not_applicable"
    no_s5 = pl.label_note(NOTE, fake_llm, pl.Config(use_s5=False))["organs"]["renal"]
    assert no_s5["documented_cause"] == "multiple"  # S5가 없으면 입원 단위 감염이 신장으로 옮겨 간다


def test_rules():
    base = {"support_ids": [1], "direct_link": False, "hedged": False, "temporal": "unknown", "response_to_treatment": "unknown"}
    assert pl.decide(dict(base, direct_link=True), False) == "explicit"
    assert pl.decide(dict(base, direct_link=True, hedged=True), False) == "hedged"
    assert pl.decide(dict(base, temporal="before_or_at_onset"), False) == "implied"
    assert pl.decide(dict(base, temporal="before_or_at_onset"), True) == "undocumented"
    assert pl.decide(dict(base, temporal="before_or_at_onset", response_to_treatment="yes"), True) == "implied"
    assert pl.decide(dict(base, support_ids=[], direct_link=True), False) == "undocumented"


def test_s6():
    sents = pl.split_note(NOTE)
    adm = pl.label_note(NOTE, fake_llm)["admission"]
    assert (adm["documented"], adm["status"], adm["inferable"]) == ("infection", "explicit", "infection"), adm
    # 근거 문장 없이 LLM만 감염이라 하면 기록된 감염이 아니다
    assert pl.s6_finish(sents, dict(S6_RAW, support_ids=[]))["documented"] == "not_stated"
    # 부정 문장("no evidence of infection")은 근거가 되지 않는다
    neg = pl.split_note("Course: There was no evidence of infection.\nCourse: Vancomycin was given.")
    raw = dict(S6_RAW, infection="suspected", support_ids=[0, 1])
    assert pl.s6_finish(neg, raw)["documented"] == "not_stated" and pl.s6_finish(neg, raw)["inferable"] == "infection"
    assert pl.s6_finish(neg, dict(raw, alternative_explanation=True))["inferable"] == "none"
    assert adm["sepsis"] == "infection"  # 0번 문장의 sepsis
    assert pl.s6_finish(neg, raw)["sepsis"] == "none"
    pneu = pl.split_note("Course: She was treated for pneumonia.")
    assert pl.s6_finish(pneu, dict(raw, support_ids=[0]))["sepsis"] == "none"  # 감염은 있으나 전신 감염 표현은 없다
    assert pl.s6_finish(sents, None) == {"documented": "not_stated", "inferable": "none", "sepsis": "none"}


def test_fig3_example():
    """원고 그림 3의 예시가 실제 코드에서 그대로 나오는지 확인한다(LLM 특징값은 그림대로 고정)."""
    lines = ["HPI: Admitted with fever, dysuria and hypotension.",
             "Course: On day 1 she developed acute kidney injury, creatinine 2.4 mg/dL.",
             "Course: This was felt to be secondary to urosepsis.",
             "Course: A contrast CT of the abdomen was performed on day 2.",
             "Course: Creatinine returned to baseline after antibiotics."]
    twin = lines[:2] + lines[3:]

    def fake(prompts, schema):
        out = []
        for p in prompts:
            if "dysfunction" in schema["properties"]:
                ids = [int(x) for x in re.findall(r"^\[(\d+)\]", p, re.M)]
                out.append({"dysfunction": "acute" if "renal" in p else "not_mentioned", "anchor_ids": ids})
                continue
            if "antimicrobials" in schema["properties"]:
                out.append(dict(S6_RAW, support_ids=[], entity=""))
                continue
            ids = {int(x) for x in re.findall(r"^\[(\d+)\]", p, re.M)}
            text = {int(i): t for i, t in re.findall(r"^\[(\d+)\] \([^)]*\) (.*)$", p, re.M)}
            if "candidate cause: infection" in p:
                link = any("urosepsis" in t for t in text.values())
                sup = sorted(i for i, t in text.items() if re.search(r"kidney|urosepsis|antibiotic", t))
                out.append({"direct_link": link, "hedged": link, "temporal": "before_or_at_onset", "response_to_treatment": "yes",
                            "support_ids": sup, "against_ids": [], "entity": "urosepsis"})
            elif "candidate cause: drug" in p:
                sup = [i for i, t in text.items() if "contrast" in t]
                out.append({"direct_link": False, "hedged": False, "temporal": "unknown", "response_to_treatment": "unknown",
                            "support_ids": sup, "against_ids": [], "entity": "contrast"})
            else:
                out.append({"direct_link": False, "hedged": False, "temporal": "unknown", "response_to_treatment": "unknown",
                            "support_ids": [], "against_ids": [], "entity": ""})
        return out

    a = pl.label_note("\n".join(lines), fake)["organs"]["renal"]
    b = pl.label_note("\n".join(twin), fake)["organs"]["renal"]
    assert (a["status"], a["documented_cause"], a["inferable_cause"]) == ("hedged", "infection", "infection"), a
    assert (b["status"], b["documented_cause"], b["inferable_cause"]) == ("implied", "not_stated", "infection"), b


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            print(name, fn() or "ok")
