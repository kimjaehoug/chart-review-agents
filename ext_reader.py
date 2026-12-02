"""외부 코호트 불일치 분석(13_preregistration_proxy_ko.md, B). 독립 판독기(gpt-oss-120b)가 방법 출력과 주진단을 모른 채
입원 2,424건 전부를 읽고 입원 단위 특징을 보고한다. 방법과 주진단이 어긋난 입원을 판독기 기준으로 미리 정한 범주로 나눈다.
기술 분석이다. 노트는 화면에 내지 않는다. 집계값만 출력한다.

usage: python ext_reader.py --stage judge --base-url URL --model reader
       python ext_reader.py --stage score
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

NOTES, TRUTH, CMP = "data/hallym_nonicu/notes.parquet", "data/hallym_nonicu/reference.parquet", "data/hallym_nonicu/cmp"
O = Path("data/ext_reader")
ORGAN_METHODS = ["direct", "self_reflect", "direct_think", "multi_agent_v1", "ayoub_v1", "clear_v1"]
INSTR = """You are a physician reviewing a hospital discharge summary (it may mix Korean and English). Judge only from what is written.
- presenting_problem_type: the main problem that brought the patient to this admission is an infection (including sepsis), a non-infectious problem, or unclear.
- active_infection: an active infection during this admission is documented as confirmed or suspected (yes), or not (no: absent, ruled out, past only or prophylaxis only).
- infection_onset: present_on_admission, developed_during_stay, or not_applicable if no active infection.
- infection_caused_acute_illness: infection caused or drove the acute illness or acute organ dysfunction of this admission (yes/no).
- infection_principal_reason: infection was the principal reason for this admission (yes/no).

Discharge summary:
{text}"""
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["presenting_problem_type", "active_infection", "infection_onset", "infection_caused_acute_illness",
                       "infection_principal_reason"],
          "properties": {"presenting_problem_type": {"enum": ["infection", "non_infectious", "unclear"]},
                         "active_infection": {"enum": ["yes", "no"]},
                         "infection_onset": {"enum": ["present_on_admission", "developed_during_stay", "not_applicable"]},
                         "infection_caused_acute_illness": {"enum": ["yes", "no"]},
                         "infection_principal_reason": {"enum": ["yes", "no"]}}}


def judge(base_url, model):
    import reader
    llm = reader.Client(base_url, model, "medium")
    notes = pd.read_parquet(NOTES)
    O.mkdir(exist_ok=True)
    out = O / "judged.jsonl"
    done = {json.loads(l)["hadm_id"] for l in open(out)} if out.exists() else set()
    todo = notes[~notes.hadm_id.isin(done)]
    fails = 0
    with open(out, "a") as f, ThreadPoolExecutor(32) as ex:
        futs = {ex.submit(llm, INSTR.format(text=r.text), SCHEMA, 4000): int(r.hadm_id) for r in todo.itertuples()}
        for fu in as_completed(futs):
            try:
                f.write(json.dumps({"hadm_id": futs[fu], **fu.result()}) + "\n")
            except Exception as e:  # 판독 실패는 기록하고 분석에서 뺀다(보고). 재시도 없음
                fails += 1
                f.write(json.dumps({"hadm_id": futs[fu], "error": repr(e)[:200]}) + "\n")
    print(f"judge todo={len(todo)} fails={fails}")


def category(pred, dx, r):
    """방법 판정(pred)과 주진단(dx)이 어긋난 입원의 판독기 기준 범주."""
    if pred and not dx:
        if r["infection_principal_reason"] == "yes":
            return "reader_sides_with_method:infection_principal"
        if r["infection_caused_acute_illness"] == "yes":
            return "concept:infection_caused_illness_not_principal"
        return "method_error:no_infection_cause"
    if r["active_infection"] == "no":
        return "note:no_active_infection_documented"
    if r["infection_caused_acute_illness"] == "yes":
        return "method_error:infection_caused_illness"
    return "reader_sides_with_method:infection_not_cause"


def score():
    from score_gold import admission_pred

    def load(f):
        return {r["hadm_id"]: r for r in map(json.loads, open(f))}
    g = pd.read_parquet(TRUTH).set_index("hadm_id")
    j = load(O / "judged.jsonl")
    ok = [h for h in g.index if h in j and "error" not in j[h]]
    print(f"admissions={len(g)} reader failures excluded={len(g) - len(ok)}")
    g = g.loc[ok]
    dx = g.dx_class.eq("infectious").values
    rd = pd.DataFrame([j[h] for h in g.index], index=g.index)
    r_cause = rd.infection_caused_acute_illness.eq("yes").values
    r_princ = rd.infection_principal_reason.eq("yes").values
    print(f"reader vs principal diagnosis: kappa(principal)={cohen_kappa_score(dx, r_princ):.3f} "
          f"kappa(caused illness)={cohen_kappa_score(dx, r_cause):.3f} reader infection-caused share={r_cause.mean():.3f}")
    s6, da = load(f"{CMP}/s6v2.jsonl"), load(f"{CMP}/direct_admission.jsonl")
    preds = {"labeller": np.array([h in s6 and "error" not in s6[h] and s6[h]["s6v2"]["attributed"] == "infection" for h in g.index]),
             "same_question": np.array([h in da and "error" not in da[h] and da[h]["direct_admission"]["attributed"] == "infection"
                                        for h in g.index])}
    for m in ORGAN_METHODS:
        recs = load(f"{CMP}/{m}.jsonl")
        preds[m] = np.array([admission_pred(recs.get(h, {"error": 1}), "inferable_cause") for h in g.index])
    rows, cats = {}, {}
    for m, p in preds.items():
        dis = p != dx
        c = pd.Series([category(p[i], dx[i], rd.iloc[i]) for i in np.where(dis)[0]], dtype=object)
        cats[m] = (c.value_counts() / max(len(c), 1)).round(3).to_dict()
        rows[m] = {"kappa_vs_dx": cohen_kappa_score(dx, p), "kappa_vs_reader_cause": cohen_kappa_score(r_cause, p),
                   "kappa_vs_reader_principal": cohen_kappa_score(r_princ, p), "discordant_with_dx": int(dis.sum()),
                   "method_error_share": float(c.str.startswith("method_error").mean()) if len(c) else np.nan,
                   "method_errors_per_100": 100 * float(c.str.startswith("method_error").sum()) / len(g)}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("categories of discordant admissions (share):")
    for m, c in cats.items():
        print(f"  {m}: {c}")
    # 미리 정한 비교: 판독기 기준 방법 오류(100건당), 라벨러 빼기 방법, 입원 부트스트랩 2,000회
    err = {m: np.array([(p[i] != dx[i]) and category(p[i], dx[i], rd.iloc[i]).startswith("method_error") for i in range(len(g))])
           for m, p in preds.items()}
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(g), len(g)) for _ in range(2000)]
    for m in preds:
        if m == "labeller":
            continue
        d = [100 * (err["labeller"][i].mean() - err[m][i].mean()) for i in idx]
        print(f"method errors per 100, labeller minus {m}: {100 * (err['labeller'].mean() - err[m].mean()):.1f} "
              f"({np.percentile(d, 2.5):.1f}, {np.percentile(d, 97.5):.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["judge", "score"])
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    args = ap.parse_args()
    judge(args.base_url, args.model) if args.stage == "judge" else score()


if __name__ == "__main__":
    main()
