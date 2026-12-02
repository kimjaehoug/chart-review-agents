"""합성 정답지 v2 채점: 라벨러 출력(jsonl)을 사례 골격의 정답과 장기 단위로 맞춘다.

usage: python score_synth.py --cases data/pilot/cases.jsonl --labels data/pilot/labels_qwen36_full.jsonl \
           [--fidelity data/pilot/notes_gemma31_fidelity.csv]
정답이 있는 장기(not_applicable이 아닌 장기)만 원인 지표에 쓴다. 라벨러가 급성 부전을 못 잡거나 실행이 실패하면 "missed"로 센다.
--fidelity를 주면 충실도 검사를 통과한 사례만 따로 한 번 더 보고한다.
"""
import argparse
import json

import pandas as pd
from sklearn.metrics import classification_report, f1_score

STATUS_OF_LEVEL = {"explicit": "explicit", "hedged": "hedged", "implied": "implied",
                   "admission_only": "undocumented", "omitted": "undocumented"}


def rows(cases, labels):
    out = []
    for cid, c in cases.items():
        lab = labels.get(cid)
        if lab is None:
            continue
        for o, v in c["organs"].items():
            # 실행 실패는 빼지 않고 모든 장기를 놓친 것으로 센다 (방법 간 비교가 부풀지 않게)
            p = lab["organs"][o] if "error" not in lab else {"dysfunction": "error"}
            acute = p["dysfunction"] == "acute"
            out.append({"case_id": cid, "organ": o, "level": v["level"], "involved": v["level"] != "not_applicable",
                        "pred_acute": acute, "pair": c["pair_of"] is not None, "changed": c["changed_organ"] == o,
                        "true_doc": v["truth_documented"], "true_inf": v["truth_inferable"],
                        "true_status": STATUS_OF_LEVEL.get(v["level"], "not_applicable"),
                        "pred_doc": p["documented_cause"] if acute else "missed",
                        "pred_inf": p["inferable_cause"] if acute else "missed",
                        "pred_status": p["status"] if acute else "missed"})
    return pd.DataFrame(out)


def report(d, title):
    inv = d[d.involved]
    print(f"\n## {title}: cases={d.case_id.nunique()} involved organs={len(inv)}")
    print(f"dysfunction recall={inv.pred_acute.mean():.3f}  false acute on uninvolved={d[~d.involved].pred_acute.mean():.3f}")
    for t, p, name in [("true_doc", "pred_doc", "documented cause"), ("true_inf", "pred_inf", "inferable cause"),
                       ("true_status", "pred_status", "documentation status")]:
        labs = sorted(set(inv[t]))
        print(f"\n{name}: macro-F1={f1_score(inv[t], inv[p], labels=labs, average='macro', zero_division=0):.3f} "
              f"acc={(inv[t] == inv[p]).mean():.3f}")
        print(pd.crosstab(inv[t], inv[p]).to_string())
    print("\nby level (documented cause correct):")
    print(inv.groupby("level").apply(lambda g: pd.Series({"n": len(g), "acc": (g.true_doc == g.pred_doc).mean()}),
                                     include_groups=False).to_string())
    ch = d[d.changed]
    if len(ch):
        moved = ~ch.pred_status.isin(["explicit", "hedged"])
        print(f"\npairs: changed organs={len(ch)}, labelled out of explicit/hedged={moved.mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--fidelity", default=None)
    args = ap.parse_args()
    cases = {c["case_id"]: c for c in map(json.loads, open(args.cases))}
    labels = {r["hadm_id"]: r for r in map(json.loads, open(args.labels))}  # 같은 id는 마지막 기록
    d = rows(cases, labels)
    report(d, "all")
    if args.fidelity:
        f = pd.read_csv(args.fidelity)
        bad = set(f[f.fail].case_id)
        report(d[~d.case_id.isin(bad)], "fidelity-passing cases only")


if __name__ == "__main__":
    main()
