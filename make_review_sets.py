"""심사 대응 실험 자료(09_preregistration_review_ko.md). 노트 원문은 출력하지 않는다.

stage targets: 판독기에 줄 대상 목록을 만든다.
  - challenge_targets.csv: 합성 시험 표본의 짝이 아니고 충실도 검사를 통과한 사례에서, 장기 순서상 첫 명시 장기(원인이
    감염 또는 대안)마다 변형 4개(pronoun, noun_phrase, hedged, negated)
  - edits_targets.csv: 기존 쌍 편집 200건의 대상 장기
stage build: 판독기 출력으로 노트를 만든다.
  - challenge_notes.parquet: 변형 노트(hadm_id = case_id*10 + 변형 번호), challenge_meta.csv(기대 라벨)
  - neutral_edited.parquet, neutral_edits.csv: 판독기가 찾은 원인 문장을 원문에서 지운 노트(문장을 못 찾으면 제외)
  - verify_targets.csv: 변형 노트의 대상 장기를 판독기가 다시 읽을 목록

usage: python make_review_sets.py --stage targets|build --out data/review
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from reader import split

ORGANS = ["cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological"]
VARIANTS = {"pronoun": 1, "noun_phrase": 2, "hedged": 3, "negated": 4}
EXPECT = {"pronoun": "explicit", "noun_phrase": "explicit", "hedged": "hedged", "negated": "withdrawn"}


def cause_text(case, v):
    return f"infection ({case['infection_source']})" if v["truth_documented"] == "infection" else v["alt_text"]


def targets(out):
    cases = [json.loads(line) for line in open("data/synth_test/cases.jsonl")]
    f = pd.read_csv("data/synth_test/notes_fidelity.csv")
    bad = set(f[f.fail].case_id)
    rows = []
    for c in cases:
        if c["pair_of"] is not None or c["case_id"] in bad:
            continue
        for o in ORGANS:
            v = c["organs"][o]
            if v["level"] == "explicit":
                if v["truth_documented"] in ("infection", "alternative"):
                    rows += [{"hadm_id": c["case_id"], "organ": o, "cause": cause_text(c, v), "variant": k,
                              "planted": v["truth_documented"]} for k in VARIANTS]
                break
    t = pd.DataFrame(rows)
    t[["hadm_id", "organ", "cause", "variant"]].to_csv(out / "challenge_targets.csv", index=False)
    t[["hadm_id", "organ", "variant", "planted"]].to_csv(out / "challenge_plan.csv", index=False)
    e = pd.read_csv("data/edits/edits.csv")[["hadm_id", "organ"]]
    e.to_csv(out / "edits_targets.csv", index=False)
    print(f"challenge cases={t.hadm_id.nunique()} rows={len(t)} planted={t.drop_duplicates('hadm_id').planted.value_counts().to_dict()}; edits={len(e)}")


def build(out):
    rw = [r for r in map(json.loads, open(out / "rewrite.jsonl")) if "error" not in r]
    plan = pd.read_csv(out / "challenge_plan.csv")
    notes, meta = [], []
    for r in rw:
        vid = int(r["hadm_id"]) * 10 + VARIANTS[r["variant"]]
        notes.append({"hadm_id": vid, "text": r["text"]})
        p = plan[(plan.hadm_id == r["hadm_id"]) & (plan.variant == r["variant"])].iloc[0]
        meta.append({"hadm_id": vid, "case_id": int(r["hadm_id"]), "organ": r["organ"], "variant": r["variant"],
                     "planted": p.planted, "expect": EXPECT[r["variant"]], "replaced": r["replaced"]})
    pd.DataFrame(notes).to_parquet(out / "challenge_notes.parquet")
    m = pd.DataFrame(meta)
    m.to_csv(out / "challenge_meta.csv", index=False)
    m[["hadm_id", "organ"]].to_csv(out / "verify_targets.csv", index=False)

    orig = pd.read_parquet("data/edits/orig.parquet").set_index("hadm_id")
    loc = [r for r in map(json.loads, open(out / "locate.jsonl")) if "error" not in r]
    ed, em = [], []
    for r in loc:
        if not r["sentence_ids"]:
            continue
        text = orig.loc[r["hadm_id"], "text"]
        sents = split(text)
        new = text
        for i in r["sentence_ids"]:
            new = new.replace(sents[i], "", 1)
        if new != text:
            ed.append({"hadm_id": r["hadm_id"], "text": new})
            em.append({"hadm_id": r["hadm_id"], "organ": r["organ"], "deleted": len(r["sentence_ids"])})
    pd.DataFrame(ed).to_parquet(out / "neutral_edited.parquet")
    pd.DataFrame(em).to_csv(out / "neutral_edits.csv", index=False)
    print(f"challenge notes={len(m)} by variant={m.variant.value_counts().to_dict()} (rewrite failures={len(plan) - len(m)}); "
          f"neutral edits={len(em)} of {len(loc)} located (none found={sum(1 for r in loc if not r['sentence_ids'])})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["targets", "build"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targets(out) if args.stage == "targets" else build(out)


if __name__ == "__main__":
    main()
