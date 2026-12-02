# Chart review agents

Code and synthetic data for **"Chart review agents scale physician judgement of what made patients ill to entire note collections"** (Kim and Cho).

The labeller turns the cause of each organ's dysfunction into data. It splits physician chart review into stages, and a language-model agent carries out each stage. A rule-based orchestrator, written in code, decides every label. For each of the six SOFA organ systems, the labeller reports:

- whether dysfunction is acute;
- the documented cause and its documentation status: explicit, hedged, implied or not stated;
- the inferable cause;
- an attributed cause, kept separate from the other two;
- the sentences that support each label.

At the admission level, it reports whether the admission is attributable to infection.

## Contents

| Path | What it is |
|---|---|
| `labeler/pipeline.py` | Organ-level labeller. It contains the structure agent (S0), the problem-representation agent (S1), illness-script retrieval (S2), the hypothesis-testing agents (S3), the causality rules (S4) and code verification of evidence (S5). |
| `labeler/clinical_scripts.py` | Illness scripts: a cited table of candidate causes for each organ |
| `labeler/s3b.py` | Organ attribution agent, for organs that have no documented or inferable cause |
| `labeler/s6v2.py`, `labeler/run_s6v2.py` | Admission-level attribution agent (S6) and its rules |
| `labeler/run_labeler.py`, `labeler/run_labeler_ko.py` | Command-line runners. The `_ko` runner adds a lexicon for notes that mix Korean and English. |
| `baselines/run_baselines.py` | Comparators adapted to the same schema and model: single agent, self-reflection, extended reasoning, extractor–reviewer, structured clinical (Ayoub et al.) and CLEAR |
| `baselines/direct_admission.py` | The labeller's admission-level question asked in one prompt ("same question, one prompt") |
| `make_cases_v2.py`, `gen_summaries.py`, `fidelity_v2.py` | Synthetic notes: the plan (answer key) sampler, the note writer and the rule-based fidelity check |
| `make_edits.py`, `score_edits.py` | Paired edits of real notes |
| `score_*.py`, `compare_table.py` | Scoring for each evaluation |
| `reader.py`, `evidence_check.py`, `make_review_sets.py`, `ext_reader.py` | Independent reader, plus the evidence and disagreement analyses |
| `same_info.py`, `icd_organ.py` | Same question with the same sentences; ICD-code reference for organ-specific causes |
| `train_small.py`, `score_small.py`, `posthoc_small_*.py`, `posthoc_score_small_ext.py` | Smaller model trained on agent labels |
| `posthoc_cpu.py` | Post hoc analyses: Holm adjustment and coverage–precision by documentation tier |
| `posthoc_physician_organ.py` | Organs matched to the physicians' recorded source of infection or alternative diagnosis: coverage, precision and balanced accuracy by documentation tier (Supplementary Note 6) |
| `posthoc_synth_cluster.py`, `posthoc_reader_cluster.py` | Synthetic-set intervals and comparisons resampled by plan, so that an original note and its twin are drawn together (as reported in the paper) |
| `test_p0.py`, `test_s6v2.py` | Unit tests. They need no GPU and no patient data, and they reproduce the worked example of Fig. 3. |
| `data/synth_test/` | Synthetic test set: plans and answer key (`cases.jsonl`), generation prompts, the 515 notes, fidelity results, and comparator outputs (`cmp/`) |
| `data/v3/synth_test/` | Labeller and ablation outputs on the synthetic test set. The comparator files here link to `data/synth_test/cmp/`. |
| `HASHES.sha256` | SHA-256 hashes of the released code |

Code comments are in Korean. File, directory and method names, such as `s6v2`, `clear_v1` and `data/v3`, are the ones the code had when it was frozen. They are left unchanged so that the hashes can be checked. They all refer to the final configuration described in the paper.

## Running

The agents call an OpenAI-compatible server. In the paper this was vLLM serving `Qwen/Qwen3.6-35B-A3B` with temperature 0.

```bash
uv sync                                   # Python >= 3.12
python test_p0.py && python test_s6v2.py  # no GPU or data needed

vllm serve Qwen/Qwen3.6-35B-A3B --port 8000
python labeler/run_labeler.py --notes notes.parquet --out labels.jsonl \
    --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.6-35B-A3B
python labeler/run_s6v2.py --notes notes.parquet --out s6.jsonl --model Qwen/Qwen3.6-35B-A3B
```

The notes file needs two columns: `hadm_id` and `text`.

To score the synthetic test set from the released outputs, with the plan-level bootstrap reported in the paper (`score_synth_test.py` gives the earlier note-level version):

```bash
python posthoc_synth_cluster.py --cases data/synth_test/cases.jsonl --dir data/v3/synth_test \
    --fidelity data/synth_test/notes_fidelity.csv
```

Bootstrap P values in the post hoc scripts are computed as (k+1)/(B+1), so the smallest attainable two-sided value with 2,000 resamples is 0.001.

## Data

- **Synthetic test set:** included in this repository. The notes were written by Gemma-4-31B-it from plans, and contain no patient data.
- **MIMIC-IV-Note 2.2 and MIMIC-IV 3.1:** available to credentialed users from PhysioNet. Outputs on these notes are not released, because they quote note text.
- **Physician adjudications of MIMIC-IV admissions:** available from the corresponding author on reasonable request to users credentialed for MIMIC-IV-Note.
- **External cohort:** cannot be shared under the institutional approval.

## Licence

The code is released under the MIT licence. The synthetic data are released under CC BY 4.0.
