"""같은 질문·같은 정보 비교(12_preregistration_same_info_ko.md). S6가 받는 문장(v2_sentences)을 그대로 주고
판정 방식만 바꾼다. 노트와 문장은 화면에 내지 않는다. 집계값만 출력한다.

arm
- one_step: S6와 같은 머리말과 문장에 입원 단위 질문 하나(direct_admission과 같은 질문)를 묻는다.
- one_step_think: one_step과 같고 확장 추론을 켠다.
- features_model: S6 프롬프트 그대로, 스키마 끝에 모델 자신의 판정(infection_cause)을 더한다.
  같은 응답의 특징값에 S6 규칙(v2_finish)을 적용한 판정과 짝지어 비교한다.

usage: python same_info.py --stage run --arm one_step --set external --base-url URL --model qwen36
       python same_info.py --stage score
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "labeler")
from pipeline import render, split_note  # noqa: E402
from s6v2 import V2_SCHEMA, v2_finish, v2_prompt, v2_sentences  # noqa: E402

SETS = {"external": ("data/hallym_nonicu/notes.parquet", "data/hallym_nonicu/reference.parquet", "data/hallym_nonicu/cmp"),
        "mimic": ("data/gold_locked/gold_locked_notes.parquet", "data/gold_locked/gold_locked_labels.parquet", "data/gold_locked/cmp_v2")}
ARMS = ["one_step", "one_step_think", "features_model"]
O = Path("data/same_info")
HEADER = ("You are a physician reviewing a chart. Use ONLY the sentences below from one discharge summary. "
          "Do not assume anything not written.\n")
QUESTION = ("Question: was infection the cause of the acute illness or acute organ dysfunction in this admission? "
            "Answer true if infection caused or drove it, false if the acute illness was due to something else or there was no active infection. "
            "evidence_ids: ids of up to 10 key sentences you used. Return JSON.")
ONE_SCHEMA = {"type": "object", "required": ["infection_cause", "evidence_ids"],
              "properties": {"infection_cause": {"type": "boolean"},
                             "evidence_ids": {"type": "array", "maxItems": 10, "items": {"type": "integer"}}}}
FINAL = ("\n- infection_cause: finally, your own judgement: was infection the cause of the acute illness or acute organ dysfunction "
         "in this admission? true if infection caused or drove it, false if the acute illness was due to something else or there was "
         "no active infection.")
FEAT_SCHEMA = {**V2_SCHEMA, "required": V2_SCHEMA["required"] + ["infection_cause"],
               "properties": {**V2_SCHEMA["properties"], "infection_cause": {"type": "boolean"}}}


def run(arm, name, base_url, model):
    from run_labeler import OpenAIBackend
    think = arm == "one_step_think"
    llm = OpenAIBackend(base_url, model, max_tokens=14000 if think else 1500, thinking=think)
    notes = pd.read_parquet(SETS[name][0])
    out = O / f"{name}_{arm}.jsonl"
    O.mkdir(exist_ok=True)
    done = {r["hadm_id"] for r in map(json.loads, open(out)) if "error" not in r} if out.exists() else set()
    todo = notes[~notes.hadm_id.isin(done)]

    def one(text):
        sents = split_note(text)
        view = v2_sentences(sents)
        if arm == "features_model":
            raw = llm([v2_prompt(view) + FINAL], FEAT_SCHEMA)[0]
            return {"model": "infection" if raw["infection_cause"] else "none", "rules": v2_finish(sents, raw)["attributed"]}
        raw = llm([HEADER + render(view) + "\n" + QUESTION], ONE_SCHEMA)[0]
        return {"model": "infection" if raw["infection_cause"] else "none"}

    t0, fails = time.time(), 0
    with ThreadPoolExecutor(64) as ex, open(out, "a") as f:
        futs = {ex.submit(one, r.text): int(r.hadm_id) for r in todo.itertuples()}
        for fu in as_completed(futs):
            try:
                rec = {"hadm_id": futs[fu], **fu.result()}
            except Exception as e:  # 실패는 기록하고 감염 아님으로 센다(재시도 없음)
                fails += 1
                rec = {"hadm_id": futs[fu], "error": repr(e)[:200]}
            f.write(json.dumps(rec) + "\n")
    print(f"{name} {arm} todo={len(todo)} fails={fails} sec={time.time() - t0:.0f}")


def score():
    from score_gold import bootstrap_diff, summarise

    def load(f):
        return {r["hadm_id"]: r for r in map(json.loads, open(f))} if Path(f).exists() else {}
    for name, (_, truth, cmp) in SETS.items():
        g = pd.read_parquet(truth).set_index("hadm_id")
        y = (g.label_binary.eq("Infection") if "label_binary" in g else g.dx_class.eq("infectious")).values
        s6, da = load(f"{cmp}/s6v2.jsonl"), load(f"{cmp}/direct_admission.jsonl")
        preds = {"s6_registered": [s6.get(h, {}).get("s6v2", {}).get("attributed") == "infection" for h in g.index],
                 "same_question_whole_note": [da.get(h, {}).get("direct_admission", {}).get("attributed") == "infection" for h in g.index]}
        fails = {}
        for arm in ARMS:
            r = load(O / f"{name}_{arm}.jsonl")
            fails[arm] = sum(h not in r or "error" in r[h] for h in g.index)
            preds[arm] = [r.get(h, {}).get("model") == "infection" for h in g.index]
            if arm == "features_model":
                preds["features_rules"] = [r.get(h, {}).get("rules") == "infection" for h in g.index]
        preds = {k: np.array(v) for k, v in preds.items()}
        print(f"\n## {name}: admissions={len(g)} positive={int(y.sum())} failures={fails}")
        print(pd.DataFrame({k: summarise(y, p) for k, p in preds.items()}).T.round(3).to_string())
        # H1: 등록 S6 빼기 같은 입력 한 단계 질문. H2: 같은 응답에서 규칙 판정 빼기 모델 판정
        for ref, others in (("s6_registered", ["one_step", "one_step_think", "same_question_whole_note"]),
                            ("features_rules", ["features_model"]), ("one_step", ["same_question_whole_note"])):
            d = bootstrap_diff(y, {ref: preds[ref], **{m: preds[m] for m in others}}, ref)
            print(f"ref={ref}\n" + d.round(3).to_string(index=False))
        fr, fm = preds["features_rules"], preds["features_model"]
        print(f"rules vs model within call: agree={np.mean(fr == fm):.3f} rules_only_inf={np.mean(fr & ~fm):.3f} "
              f"model_only_inf={np.mean(~fr & fm):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "score"])
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    args = ap.parse_args()
    if args.stage == "run":
        sys.path.insert(0, "labeler")
        run(args.arm, args.set, args.base_url, args.model)
    else:
        score()


if __name__ == "__main__":
    main()
