"""근거 충실도(11_preregistration_evidence_ko.md). 명시·완곡 라벨이 인용한 근거 문장이 그 장기의 원인을 실제로 진술하는지
독립 판독기(gpt-oss-120b)가 방법을 모른 채 판정한다. 노트와 문장은 화면에 내지 않는다. 집계값만 출력한다.

stage
- build: 방법별 출력에서 항목(자료, 입원, 장기, 원인 분류, 인용 문장)을 만든다. 문장은 각 방법이 실행 때 쓴 분할로 복원한다
         (비교 방법: labeler_v06 split_note, 라벨러: labeler split_note + 저장된 S0 머리글). 순서는 고정 시드로 섞는다.
- judge: 판독기가 인용 문장만 보고 판정한다.
- score: 자료별 지지 비율, 라벨러 빼기 비교 방법, 입원 단위 쌍체 부트스트랩 2,000회.

usage: python evidence_check.py --stage build|judge|score [--base-url URL --model reader]
"""
import argparse
import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ORGANS = ["cardiovascular", "respiratory", "renal", "hepatic", "coagulation", "neurological"]
METHODS = ["ours_full", "direct", "self_reflect", "direct_think", "multi_agent_v1", "ayoub_v1", "clear_v1"]
SETS = {"mimic": ("data/gold_locked/gold_locked_notes.parquet", "data/gold_locked/cmp", "data/v3/gold_locked"),
        "external": ("data/hallym_nonicu/notes.parquet", "data/hallym_nonicu/cmp", "data/v3/hallym_nonicu"),
        "synthetic": ("data/synth_test/notes.parquet", "data/synth_test/cmp", "data/v3/synth_test")}
O = Path("data/ev")
CAUSE = {"infection": "an infection", "alternative": "a non-infectious condition",
         "multiple": "both an infection and a non-infectious condition"}
ORGAN_DESC = {"cardiovascular": "cardiovascular dysfunction (shock or hypotension)", "respiratory": "respiratory failure or hypoxaemia",
              "renal": "acute kidney injury", "hepatic": "acute liver injury or failure",
              "coagulation": "thrombocytopenia or coagulopathy", "neurological": "encephalopathy, delirium or reduced consciousness"}
INSTR = """You are a physician checking evidence quoted from a hospital discharge summary. Judge ONLY from the quoted sentences below.
Claim: the patient's {organ} was caused by {cause}.
- organ: do the quoted sentences refer to the patient's {organ}? (yes/no)
- link: do the quoted sentences themselves state that this {organ} was caused by {cause}?
  stated = they state it; hedged = they state it with uncertainty (possibly, likely, felt to be, cannot exclude);
  not_stated = they do not state this cause for this organ (for example they mention the cause and the organ problem without linking them, link it to another cause, or concern another problem).

Quoted sentences:
{quoted}"""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["organ", "link"],
          "properties": {"organ": {"enum": ["yes", "no"]}, "link": {"enum": ["stated", "hedged", "not_stated"]}}}


def splitter(folder):
    """folder의 pipeline.split_note. 같은 이름의 하위 모듈(clinical_scripts)이 섞이지 않게 매번 새로 불러온다."""
    sys.modules.pop("clinical_scripts", None)
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location(f"pipeline_{folder}", f"{folder}/pipeline.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(folder)
        sys.modules.pop("clinical_scripts", None)
    return mod.split_note


def build():
    old, new = splitter("labeler_v06"), splitter("labeler")
    items = []
    for name, (notes, cmp, v3) in SETS.items():
        text = pd.read_parquet(notes).set_index("hadm_id").text
        for m in METHODS:
            f = Path(v3 if m == "ours_full" else cmp) / f"{m}.jsonl"
            for rec in map(json.loads, open(f)):
                if "error" in rec:
                    continue
                stated = [o for o in ORGANS if rec["organs"][o]["dysfunction"] == "acute" and rec["organs"][o]["status"] in ("explicit", "hedged")
                          and rec["organs"][o]["documented_cause"] in CAUSE]
                if not stated:
                    continue
                if m == "ours_full":
                    heads = {int(k): v for k, v in (rec.get("s0_headings") or {}).items()}
                    sents = new(text[rec["hadm_id"]], heads or None)
                else:
                    sents = old(text[rec["hadm_id"]])
                for o in stated:
                    lab = rec["organs"][o]
                    ids = sorted({i for i in lab.get("evidence_sentence_ids") or [] if isinstance(i, int) and 0 <= i < len(sents)})
                    items.append({"set": name, "method": m, "hadm_id": rec["hadm_id"], "organ": o, "cause": lab["documented_cause"],
                                  "n_cited": len(lab.get("evidence_sentence_ids") or []), "n_valid": len(ids),
                                  "quoted": [sents[i]["text"] for i in ids][:10]})
    rng = np.random.default_rng(11)
    order = rng.permutation(len(items))
    O.mkdir(exist_ok=True)
    with open(O / "items.jsonl", "w") as f:
        for k in order:
            f.write(json.dumps({"item": int(k), **items[k]}) + "\n")
    df = pd.DataFrame(items)
    print(f"items={len(df)}")
    print(df.groupby(["set", "method"]).agg(n=("organ", "size"), valid_share=("n_valid", lambda x: (x > 0).mean())).round(3).to_string())


def judge(base_url, model):
    import reader
    llm = reader.Client(base_url, model, "medium")
    items = [json.loads(l) for l in open(O / "items.jsonl")]
    out = O / "judged.jsonl"
    done = {json.loads(l)["item"] for l in open(out)} if out.exists() else set()
    todo = [it for it in items if it["item"] not in done and it["quoted"]]

    def one(it):
        q = "\n".join(f"- {s}" for s in it["quoted"])
        r = llm(INSTR.format(organ=ORGAN_DESC[it["organ"]], cause=CAUSE[it["cause"]], quoted=q), SCHEMA, max_tokens=4000)
        return {"item": it["item"], "organ_ok": r["organ"], "link": r["link"]}
    fails = 0
    with open(out, "a") as f, ThreadPoolExecutor(32) as ex:
        futs = {ex.submit(one, it): it["item"] for it in todo}
        for fu in as_completed(futs):
            try:
                f.write(json.dumps(fu.result()) + "\n")
            except Exception as e:  # 판독 실패는 기록하고 채점에서 뺀다(보고)
                fails += 1
                f.write(json.dumps({"item": futs[fu], "error": repr(e)[:200]}) + "\n")
    print(f"judge todo={len(todo)} fails={fails}")


def score():
    items = pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "quoted"} for l in open(O / "items.jsonl")]).set_index("item")
    j = pd.DataFrame([json.loads(l) for l in open(O / "judged.jsonl")]).drop_duplicates("item", keep="last").set_index("item")
    d = items.join(j)
    failed = d["error"].notna() if "error" in d else pd.Series(False, index=d.index)
    if "error" in d:
        failed &= d.organ_ok.isna()
    print(f"items={len(d)} reader failures excluded={int(failed.sum())}")
    d = d[~failed]
    # 인용 문장이 없거나 모두 노트 밖이면 지지되지 않은 것으로 센다
    d["supported"] = (d.n_valid > 0) & d.organ_ok.eq("yes") & d.link.isin(["stated", "hedged"])
    rng = np.random.default_rng(0)
    for name in SETS:
        s = d[d.set == name]
        adm = s.hadm_id.unique()
        groups = {h: g for h, g in s.groupby("hadm_id")}

        def rates(ix):
            x = pd.concat([groups[adm[i]] for i in ix])
            return {m: x[x.method == m].supported.mean() for m in METHODS}
        base = rates(np.arange(len(adm)))
        bs = [rates(rng.integers(0, len(adm), len(adm))) for _ in range(2000)]
        res = {m: {"labels": int((s.method == m).sum()), "supported": base[m],
                   "ours_minus": base["ours_full"] - base[m],
                   "lo": np.nanpercentile([b["ours_full"] - b[m] for b in bs], 2.5),
                   "hi": np.nanpercentile([b["ours_full"] - b[m] for b in bs], 97.5)} for m in METHODS}
        print(f"\n## {name}: share of stated labels whose cited sentences state the cause for the organ (admissions={len(adm)})")
        print(pd.DataFrame(res).T.round(3).to_string())
        print("components:", s.groupby("method").agg(no_valid=("n_valid", lambda x: (x == 0).mean()),
                                                      organ_no=("organ_ok", lambda x: (x == "no").mean()),
                                                      not_stated=("link", lambda x: (x == "not_stated").mean())).round(3).to_dict("index"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["build", "judge", "score"])
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    args = ap.parse_args()
    {"build": build, "judge": lambda: judge(args.base_url, args.model), "score": score}[args.stage]()


if __name__ == "__main__":
    main()
