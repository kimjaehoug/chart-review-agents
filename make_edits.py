"""실제 노트 쌍 편집: 한 장기의 원인을 적은 문장을 결정적으로 지운다(07_preregistration_final_ko.md).

삭제 대상은 한 문장 안에 대상 장기 용어와 원인 용어(감염 또는 그 장기의 대안 원인 단서)가 함께 있는 문장 전부다.
인과 표현은 요구하지 않는다(라벨러 S5의 연결 규칙보다 넓게 지운다). 장기는 ORGANS 순서에서 노트마다 hadm_id로 정한
시작점부터 돌며 처음으로 대상 문장이 있는 장기를 고른다. 원문 노트와 편집 노트는 같은 hadm_id를 쓰고 파일을 나눈다.
노트 원문은 출력하지 않는다.

usage: python make_edits.py --notes data/edits/notes_pool.parquet --n 300 --out data/edits
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "labeler"))
from clinical_scripts import ALTERNATIVES, INFECTION_ANY  # noqa: E402
from pipeline import ORGAN_TERMS, ORGANS, split_note  # noqa: E402


def cause_pattern(organ):
    return "|".join([INFECTION_ANY] + [a["cue"] for a in ALTERNATIVES[organ] if a["cue"]])


def targets(text, organ):
    """대상 장기와 원인이 한 문장에 함께 나오는 문장(머리글 줄의 섹션 이름까지 본다)."""
    pat = cause_pattern(organ)
    return [s for s in split_note(text)
            if re.search(ORGAN_TERMS[organ], s["text"] + " " + s["section"], re.I) and re.search(pat, s["text"], re.I)]


def edit(text, sents):
    for s in sents:
        text = text.replace(s["text"], "", 1)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    notes = pd.read_parquet(args.notes).sample(frac=1, random_state=args.seed)
    orig, edited, meta, scanned = [], [], [], 0
    for r in notes.itertuples():
        scanned += 1
        start = int(r.hadm_id) % len(ORGANS)
        for organ in ORGANS[start:] + ORGANS[:start]:
            hits = targets(r.text, organ)
            if hits:
                new = edit(r.text, hits)
                if new != r.text:
                    orig.append({"hadm_id": int(r.hadm_id), "text": r.text})
                    edited.append({"hadm_id": int(r.hadm_id), "text": new})
                    meta.append({"hadm_id": int(r.hadm_id), "organ": organ, "deleted": len(hits)})
                break
        if len(meta) == args.n:
            break
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(orig).to_parquet(out / "orig.parquet")
    pd.DataFrame(edited).to_parquet(out / "edited.parquet")
    m = pd.DataFrame(meta)
    m.to_csv(out / "edits.csv", index=False)
    print(f"pairs={len(m)} scanned={scanned}")
    print(m.organ.value_counts().to_string(), "\ndeleted per note:", m.deleted.describe().round(2).to_dict())


if __name__ == "__main__":
    main()
