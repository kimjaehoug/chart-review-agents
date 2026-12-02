"""ICD 장기 원인 코드 대리 참조(13_preregistration_proxy_ko.md, A). 장기 부위 감염이나 감염 결합 코드(예: 패혈성 쇼크)는
감염, 장기에 특정된 비감염 원인 코드(예: 심인성 쇼크, 간신 증후군)는 대안으로 본다. 둘 다 있으면 주 분석에서 뺀다.
LLM 없이 저장된 출력만 쓴다. 집계값만 출력한다.

usage: python icd_organ.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ORGANS = ["cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological"]
METHODS = ["ours_full", "direct", "self_reflect", "direct_think", "multi_agent_v1", "ayoub_v1", "clear_v1"]
SETS = [("data/gold_locked/cmp", "data/v3/gold_locked"), ("data/edits/cmp_orig", "data/v3/edits_orig")]
GIVEN = ("infection", "alternative", "multiple")
# (ICD 판, 장기) -> 접두어. 점 없는 MIMIC 표기
INF = {
    (10, "cardiovascular"): ["R6521", "T8112"],
    (10, "respiratory"): ["J12", "J13", "J14", "J15", "J16", "J17", "J18", "J85", "J86"],
    (10, "renal"): ["N10", "N151"],
    (10, "hepatic"): ["K750", "K830"],
    (10, "neurological"): ["G00", "G01", "G02", "G05", "G06", "A390", "A85", "A86", "A87", "B003", "B004"],
    (9, "cardiovascular"): ["78552", "99802"],
    (9, "respiratory"): ["480", "481", "482", "483", "484", "485", "486", "4870", "510", "513"],
    (9, "renal"): ["5901", "5902"],
    (9, "hepatic"): ["5720", "5761"],
    (9, "neurological"): ["320", "321", "322", "3230", "3231", "3232", "3234", "324", "0360", "047", "0543", "05472"],
}
ALT = {
    (10, "cardiovascular"): ["R570", "R571", "R578", "T8110", "T8111", "T8119", "T782", "T882", "T886", "T794"],
    (10, "respiratory"): ["J810", "J68", "J70", "J951", "J952", "J9584", "I26", "T790"],
    (10, "renal"): ["K767", "N14", "T795", "N990", "O904"],
    (10, "hepatic"): ["K762", "K71", "K701", "K704", "K761", "K763"],
    (10, "coagulation"): ["D7582", "D6832", "D693", "D61810", "D61811"],
    (10, "neurological"): ["G92", "K7682", "K7201", "K7211", "K7291", "I674", "E512", "F10231", "F10921", "F10121", "G931",
                           "I60", "I61", "I62", "I63", "S06"],
    (9, "cardiovascular"): ["78551", "78559", "99801", "99809", "9950", "9954", "9584", "9994"],
    (9, "respiratory"): ["5184", "4151", "5185", "506", "508", "9581"],
    (9, "renal"): ["5724", "9585"],
    (9, "hepatic"): ["5711", "5730", "5734"],
    (9, "coagulation"): ["28984", "28731", "28411", "28412"],
    (9, "neurological"): ["34982", "5722", "4372", "2651", "2910", "29281", "3481", "430", "431", "432",
                          "800", "801", "802", "803", "804", "850", "851", "852", "853", "854"],
}
STROKE9 = re.compile(r"^43[34]\d1$")  # 뇌경색을 동반한 폐색(433.x1, 434.x1)


def reference():
    d = pd.read_csv("data/icd/icd_sub.csv", dtype={"icd_code": str})
    rows = []
    for h, g in d.groupby("hadm_id"):
        codes = list(zip(g.icd_version, g.icd_code.str.strip()))
        for o in ORGANS:
            inf = any(c.startswith(tuple(INF.get((v, o), []))) for v, c in codes if INF.get((v, o)))
            alt = any(c.startswith(tuple(ALT.get((v, o), []))) for v, c in codes if ALT.get((v, o)))
            alt |= o == "neurological" and any(v == 9 and STROKE9.match(c) for v, c in codes)
            if inf or alt:
                rows.append({"hadm_id": int(h), "organ": o, "ref": "multiple" if inf and alt else "infection" if inf else "alternative"})
    return pd.DataFrame(rows)


def load(f):
    return {r["hadm_id"]: r for r in map(json.loads, open(f))} if Path(f).exists() else {}


def predictions(ref):
    recs = {m: {} for m in METHODS}
    for cmp, v3 in SETS:
        for m in METHODS:
            recs[m].update(load(Path(v3 if m == "ours_full" else cmp) / f"{m}.jsonl"))
    out = ref.copy()
    for m in METHODS:
        field = "attributed_cause" if m == "ours_full" else "inferable_cause"
        att, doc = [], []
        for h, o in zip(ref.hadm_id, ref.organ):
            r = recs[m].get(h)
            lab = r["organs"][o] if r and "error" not in r else None
            acute = lab is not None and lab["dysfunction"] == "acute"
            att.append(lab.get(field, lab["inferable_cause"]) if acute else "missed")
            doc.append(lab["documented_cause"] if acute and lab["status"] in ("explicit", "hedged") else "missed")
        out[m], out[m + "_doc"] = att, doc
    return out


def correct(ref, pred):
    return (ref.eq("infection") & pred.isin(["infection", "multiple"])) | (ref.eq("alternative") & pred.eq("alternative"))


def metrics(d, col):
    """given_bal: 원인을 낸 장기 중 방향이 맞은 비율(감염·대안 참조 각각의 평균). bal: 놓친 장기를 틀림으로 센 균형 정확도."""
    ok = correct(d.ref, d[col])
    given = d[col].isin(GIVEN)
    per = lambda mask: np.mean([ok[mask & d.ref.eq(c)].mean() for c in ("infection", "alternative")])
    return {"given_bal": per(given), "bal": per(pd.Series(True, index=d.index)), "given_share": given.mean(),
            "n_given": int(given.sum())}


def main():
    ref = reference()
    d = predictions(ref)
    print(f"organ references: {ref.ref.value_counts().to_dict()} admissions={ref.hadm_id.nunique()}; by organ:")
    print(pd.crosstab(ref.organ, ref.ref).to_string())
    d = d[d.ref.ne("multiple")].reset_index(drop=True)
    adm = d.hadm_id.unique()
    groups = {h: g.index.values for h, g in d.groupby("hadm_id")}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([groups[adm[i]] for i in rng.integers(0, len(adm), len(adm))]) for _ in range(2000)]
    for suffix, label in (("", "primary: attributed (labeller) / inferable (comparators)"), ("_doc", "secondary: documented cause")):
        res = {}
        for m in METHODS:
            base = metrics(d, m + suffix)
            row = dict(base)
            if m != "ours_full":
                for k in ("given_bal", "bal"):
                    diffs = [metrics(x, "ours_full" + suffix)[k] - metrics(x, m + suffix)[k] for x in (d.iloc[b].reset_index(drop=True) for b in boots)]
                    row[f"{k}_diff"] = metrics(d, "ours_full" + suffix)[k] - base[k]
                    row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(diffs, [2.5, 97.5])
            res[m] = row
        print(f"\n## {label} (organ references={len(d)}, admissions={len(adm)})")
        print(pd.DataFrame(res).T.round(3).to_string())


if __name__ == "__main__":
    main()
