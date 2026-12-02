"""S6 v2 규칙 점검(가짜 LLM 출력). usage: python test_s6v2.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "labeler"))
from pipeline import split_note  # noqa: E402
from s6v2 import V2_SCHEMA, label_admission_v2, v2_finish, v2_sentences  # noqa: E402

NOTE = ("Chief Complaint: fever and hypotension.\nHistory of Present Illness: Admitted with pneumonia and septic shock.\n"
        "Hospital Course: Treated with vancomycin and cefepime. Blood cultures grew S. pneumoniae.\n"
        "Discharge Diagnosis: pneumonia. No evidence of endocarditis.")
BASE = {"presenting_problem": "pneumonia", "presenting_problem_type": "infection", "infection": "confirmed",
        "infection_onset": "present_on_admission", "infection_role": "main_reason", "antimicrobials": "yes",
        "microbiology": "positive", "noninfectious_main_cause": "", "support_ids": [1, 2], "against_ids": [], "entity": "pneumonia"}


def test_v2():
    sents = split_note(NOTE)
    assert v2_sentences(sents) == sents
    out = v2_finish(sents, BASE)
    assert out["present"] and out["attributed"] == "infection" and out["principal"] == "infection"
    # 다른 이유로 입원해 입원 중 생긴 감염: 귀속은 될 수 있어도 주된 이유는 아니다
    late = dict(BASE, presenting_problem_type="non_infectious", infection_onset="developed_during_stay", infection_role="complication")
    out = v2_finish(sents, late)
    assert out["attributed"] == "infection" and out["principal"] == "none"
    assert v2_finish(sents, dict(late, noninfectious_main_cause="stroke"))["attributed"] == "none"
    # 근거 문장이 부정문뿐이면 감염 없음
    assert not v2_finish(sents, dict(BASE, support_ids=[5], antimicrobials="unknown"))["present"]
    assert v2_finish(sents, None)["principal"] == "none"
    assert set(V2_SCHEMA["required"]) <= set(BASE)
    calls = []
    label_admission_v2(sents, lambda p, s: calls.append(p) or [BASE])
    assert len(calls) == 1 and "[0]" in calls[0][0]


if __name__ == "__main__":
    test_v2()
    print("ok")
