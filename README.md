# Evidence-Based Mental Health LLM

**Master's Thesis Project**

> An empathetic conversational AI system based on Retrieval-Augmented Generation (RAG) architecture, designed to provide compassionate mental health support through evidence-based psychological knowledge.

> **Current results are debug/pilot artefacts.** They were produced to validate the
> pipeline, prompts, retrieval metrics, and statistics, and they are **not** the
> final thesis results. Sample sizes are small, several comparisons are
> underpowered, and the automatic metrics are lexical proxies. Treat every number
> in this README as preliminary until the pre-registered human evaluation is
> complete.

## Research Question

"To what extent does augmenting an LLM with psychological knowledge via RAG improve the perceived empathy and clinical relevance of generated responses compared to a baseline LLM without retrieval?"

## Architecture

- **Base Model:** Qwen/Qwen2.5-3B-Instruct, **GGUF Q4_K_M** (~2.1 GB), executed by
  `llama-cpp-python` on the CPU. This is not a 4-bit NF4/bitsandbytes model.
- **Embedding:** sentence-transformers/all-MiniLM-L6-v2
- **Vector Store:** ChromaDB (persistent, cosine space)
- **Framework:** LangChain 1.x (`langchain-core`, `langchain-chroma`,
  `langchain-huggingface`, `langchain-text-splitters`)
- **UI:** Gradio
- **Environment:** Windows 11, Python 3.13.2, CPU generation; the embedding and
  BERTScore stack uses the CUDA 12.4 PyTorch build.

## Knowledge Sources

| Source | Role | Index | Documents |
|--------|------|-------|-----------|
| Mental Health FAQ | Clinical evidence | `clinical_evidence` | 98 |
| PubMed / PMC guidelines, systematic reviews, meta-analyses | Clinical evidence | `clinical_evidence` | 80 |
| Empathetic Dialogues | Empathetic style | `empathy_styles` | 960 |
| CounselChat | Empathetic style / therapeutic Q&A | `empathy_styles` | 937 |

> **Empathetic Dialogues is sampled, not complete.** The index uses **960
> sampled dialogues**, chosen for reproducible CPU indexing and bounded corpus
> size. It is **not** the full ~25k-dialogue corpus, so counts in the table are
> corpus counts, not dataset sizes.

Data preparation is explicit about provenance:

- **CounselChat** uses `questionTitle`, `questionText`, `topic`, `questionLink`, and
  `answerText`, and keeps title, URL, topic, and license metadata for citation.
- **PubMed** uses a two-step PubMed -> PMC lookup. PubMed supplies the real
  publication types (guideline, systematic review, meta-analysis); PMC supplies
  the abstract, conclusions, license, and full-text-derived evidence. The active
  list `data/pubmed_articles/curated_sources.csv` freezes the 80 records used in
  the current index (`pmid`, `pmc_id`, or `url`); all 80 are systematic reviews,
  meta-analyses, or practice guidelines according to PubMed. The same records are
  also available as `curated_sources_candidates.csv` with priority and
  `curation_status` columns. The active list is explicitly marked "pending manual
  appraisal": edit it only if that appraisal changes inclusion, then rebuild both
  indexes. Removing the file falls back to the targeted PubMed search.
- Cleaning removes HTML, `\xa0`, pandas `Series` artifacts, control characters,
  and duplicate documents. A machine-readable
  `data/processed/data_quality_report.json` records counts and metadata
  completeness per source.

### Dual index

Styles and evidence are deliberately kept in **separate Chroma collections** so
that empathetic dialogue examples cannot crowd out clinical evidence:

- `clinical_evidence` — FAQ + PubMed/PMC passages used by the default RAG arm.
- `empathy_styles` — Empathetic Dialogues + CounselChat examples, available only
  when `RETRIEVAL_INCLUDE_STYLE=True`.
- `empathy_rag` — legacy single collection, kept only as a fallback.

Source weights (`SOURCE_WEIGHTS`) and per-source quotas (`SOURCE_QUOTAS`) are set
in `config.py`. Both collections use cosine space and chunk-level deduplication.

## Retrieval design

`retrieval.py` implements `DualIndexRetriever` with:

- history-based query enrichment (last 3 user turns);
- source filtering and source weighting;
- duplicate removal by normalised content **and** a cap of one chunk per source
  document (so one long PubMed review cannot fill the context window);
- a minimum similarity threshold (`RETRIEVAL_MIN_SCORE = 0.20`);
- MMR diversification (`RETRIEVAL_MMR_LAMBDA = 0.70`);
- an optional cross-encoder reranker (off by default);
- a JSON-serialisable trace with query, per-index counts, similarity, weighted
  score, rank, chunk ID, source, title, and URL.

Retrieval can be run against `evidence`, `style`, or `both` indexes explicitly
(`retrieve_with_trace(..., store="evidence")`); the default RAG arm uses
evidence only (`RETRIEVER_K = 4`, `RETRIEVER_FETCH_K = 30`).

## Evaluation

Automatic metrics are **supplementary**; the pre-registered human evaluation
remains the primary outcome.

- `04_evaluation.py` — multi-seed RAG vs baseline generation, effect sizes, 95%
  bootstrap CIs, two-sided paired tests, Holm correction, mixed-effects models,
  and power/MDE.
- `04_evaluation_extended.py` — thin wrapper around `04_evaluation.py`.
- `07_rag_evaluation.py` — RAG-specific evaluation with conditions `rag`,
  `baseline`, `placebo` (random context), `oracle` (reference/rubric context),
  `rag_k1`, and `rag_k8`.
- RAG metrics in `rag_metrics.py`: groundedness, claim-level faithfulness,
  citation accuracy/coverage, context precision/recall, and answer relevance.
  Faithfulness scores only declarative sentences that make a checkable clinical
  claim (a fixed clinical vocabulary separates claims from empathic validation)
  and is NaN when the response makes no such claim. These are transparent
  lexical proxies, not NLI judgements; this limitation is reported alongside the
  results.

Retrieval metrics (hit rate, MRR, nDCG at k = 1, 3, 5, 10) are judged separately
per index:

- **Clinical items -> evidence index.** Relevance is graded content-word overlap
  between a retrieved passage and the clinical content of the reference answer
  plus red flags; a passage is binary-relevant at
  `RETRIEVAL_RELEVANCE_THRESHOLD = 0.50`. The behavioural
  `expected_clinical_points` (validate, recommend, screen) are *not* used as
  retrieval targets because they cannot appear in a PubMed abstract.
- **Empathy items -> style index.** A style example is relevant when its
  topic/emotion metadata matches the scenario emotion (with a documented alias
  map). This is a diagnostic of the separate style index; style retrieval is not
  part of the default RAG condition.

Grounded generation places the retrieved passages in the **user turn** directly
before the question and appends the citation instruction **after** the question.
Smoke tests showed that Qwen 2.5 3B ignored evidence placed in a second system
message and often ignored an instruction placed before the question; the same
instruction was followed when it came last in the user turn. The baseline
receives the same system prompt and question without the context block or the
citation instruction.

The optional reranker can be benchmarked with
`07_rag_evaluation.py --retrieval-only --reranker`. It is disabled by default:
in the frozen **pilot** benchmark it improved style retrieval but **reduced**
evidence retrieval at k = 1–5 (evidence hit@5 0.619 → 0.524), so it is not used
for the default evidence index.

| Index | k | Hit rate (cosine+MMR) | Hit rate (+reranker) |
|---|---:|---:|---:|
| Evidence | 1 | 0.333 | 0.143 |
| Evidence | 5 | 0.619 | 0.524 |
| Evidence | 10 | 0.810 | 0.810 |
| Style | 1 | 0.133 | 0.233 |
| Style | 5 | 0.367 | 0.600 |
| Style | 10 | 0.500 | 0.667 |

The pilot automatic scope separates a three-seed core comparison from descriptive
diagnostics:

- **Core:** 51 scenarios × 3 seeds × `rag`/`baseline` (306 responses). Paired
  tests, bootstrap CIs, effect sizes, Holm correction, mixed models, and power
  refer to this balanced set.
- **Diagnostics:** 51 scenarios × 1 seed × `placebo`, `oracle`, `rag_k1`,
  `rag_k8` (204 responses). These are descriptive mechanism checks, not
  confirmatory tests; the one-seed design is stated in the results.
- `08_merge_rag_responses.py` merges the two response files after checking for
  duplicate (seed, scenario, condition) cells.
  `07_rag_evaluation.py --analyze-only merged_responses.csv` then recomputes the
  condition summaries and statistics on the combined set.

### Latest automatic pilot run (debug; not thesis results)

> This run is a **pipeline and statistics smoke test**, not a confirmatory
> experiment. It is retained to show that every metric and manifest can be
> regenerated end-to-end. Do not quote these numbers as final thesis findings.

The pilot run used the frozen corpus and indexes: 51 scenarios (21 clinical, 30
empathy), three seeds for the core comparison (306 responses) and seed 42 for the
diagnostic conditions (204 responses). Retrieval was evaluated once per scenario.

Retrieval, frozen pilot indexes:

| Index | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Clinical evidence (21) | 0.333 | 0.524 | 0.619 | 0.810 | 0.454 | 0.511 |
| Empathy style (30) | 0.133 | 0.300 | 0.367 | 0.467 | 0.236 | 0.292 |

Core paired comparisons (seeds averaged within scenario, n = 51; two-sided,
Holm-corrected):

| Metric | Δ (RAG − baseline) | Effect | 95% CI | p (Holm) |
|---|---:|---|---:|---:|
| Citation coverage | +0.137 | d = 1.79 | +0.116 … +0.158 | < .001 |
| Response length (chars) | +201.1 | d = 2.02 | +173.5 … +227.6 | < .001 |
| Answer relevance | −0.035 | d = −0.55 | −0.052 … −0.017 | < .001 |
| Empathy markers | +0.294 | d = 0.25 | −0.007 … +0.627 | .076 |

Mechanism diagnostics (seed 42; descriptive):

- RAG > placebo on groundedness: +0.120 (d = 0.67, Holm p < .001).
- RAG vs placebo on citation accuracy/coverage and context precision/recall:
  no significant difference. RAG vs oracle on context recall: 0.140 vs 0.601
  (d = −2.85, Holm p < .001), showing that retrieved evidence still covers only
  a fraction of the reference facts.
- k = 8 > k = 1 on context precision (0.905 vs 0.333), context recall (0.216 vs
  0.046), and groundedness (0.369 vs 0.175), all Holm p < .001.
- 68.6% of RAG responses contained at least one citation; cited-only lexical
  accuracy was 0.181. Faithfulness was evaluable in 89/153 RAG responses because
  many empathic replies made no checkable clinical claim; no significant
  difference from placebo.
- All mixed-effects models fitted after falling back from L-BFGS to BFGS on
  boundary covariance. With 51 scenario pairs only large effects are adequately
  powered; the observed empathy-marker effect (d = 0.25) would need about 124
  scenarios, so that comparison is underpowered and must not be interpreted as
  equivalence.

Outputs: `results/rag_eval_final/20261116T131810Z/` (local, git-ignored).
`--analyze-only` recomputes context metrics from stored passages, so
`responses_recomputed.csv` is the analysis copy of the merged responses.

## Scripts

| Script | Description |
|--------|-------------|
| `00_setup.py` | Verify Python, packages, embeddings, Chroma, GGUF checksum, and configuration |
| `01_data_preparation.py` | Load, clean, and validate all datasets; write quality report and run manifest |
| `01b_build_test_set.py` | Build clinical-accuracy and empathy test scenarios |
| `02_knowledge_base.py` | Build the `clinical_evidence` and `empathy_styles` collections |
| `03_rag_pipeline.py` | Dual-index retrieval + guarded GGUF generation |
| `04_evaluation.py` | Multi-seed RAG vs baseline evaluation (supplementary), checkpoint/resume |
| `04_evaluation_extended.py` | Compatibility wrapper around `04_evaluation.py` with separate outputs |
| `05_web_demo.py` | Gradio interface with RAG/baseline toggle, privacy notice, citations, blind mode, session export |
| `06_human_evaluation.py` | Blinded A/B packets, ICC/kappa, paired effects, and power/MDE |
| `07_rag_evaluation.py` | Retrieval metrics and RAG-specific multi-condition evaluation, checkpoint/resume |
| `08_merge_rag_responses.py` | Merge split core/diagnostic response files and record input hashes |
| `run_logging.py` | Run IDs, timestamps, seeds, config snapshot, prompt/corpus hashes, package versions |
| `retrieval.py` | Dual-index retriever, MMR, reranker, traces, and retrieval metrics |
| `rag_metrics.py` | Groundedness, faithfulness, citation, and context metrics |
| `stats_utils.py` | Bootstrap CIs, effect sizes, two-sided tests, Holm, mixed models, power |
| `data_quality.py` | Cleaning, artifact detection, document builders, and deduplication |
| `safety.py` | Crisis detection and post-generation safety filter |
| `HUMAN_EVALUATION_PROTOCOL.md` | Pre-specified human measures, blinding, reliability, and analysis plan |
| `CONSENT_AND_PRIVACY.md` | Bilingual consent, privacy, crisis-resource, and research-use notice |
| `tests/` | Safety, retrieval, data-quality, statistics, prompt, logging, and demo regression tests |

## Setup and reproducibility

### Validated environment

- **Python 3.13.2** on Windows 11; `pyproject.toml` supports `>=3.11,<3.14`.
- `requirements.txt` contains **exact direct pins** for every runtime package.
- `requirements.lock` is the full transitive dependency closure (147 packages)
  generated from that environment. It deliberately does **not** contain
  `accelerate`, `bitsandbytes`, or `langchain-community`: the legacy
  HuggingFace/NF4 loader was removed.
- CUDA builds are unified on **CUDA 12.4** (`torch==2.6.0+cu124`). GGUF
  generation itself runs on the CPU; CUDA is used by embeddings and BERTScore.
- `setup_local.bat` checks the Python version, creates `.venv`, installs the
  CUDA 12.4 PyTorch wheels, installs the **prebuilt CPU wheel** of
  `llama-cpp-python==0.3.8`, installs the pinned requirements, and runs
  `00_setup.py`.

Manual equivalent:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install llama-cpp-python==0.3.8 --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --prefer-binary
pip install -r requirements.txt
copy .env.example .env
python 00_setup.py
```

`00_setup.py` checks the Python version, imports every core package, runs an
embedding smoke test, writes/reads an in-memory Chroma collection, verifies the
GGUF file and its SHA-256, and reports missing configuration. Useful flags:
`--offline`, `--skip-model`, `--skip-checksum`.

### Environment variables and offline mode

Copy `.env.example` to `.env` (git-ignored) and set at least:

- `ENTREZ_EMAIL` — a real contact address; PubMed search refuses to run with the
  placeholder.
- `HF_TOKEN` — optional, raises Hugging Face rate limits. Never commit it.
- `EMPATHYRAG_OFFLINE=1` or `HF_HUB_OFFLINE=1` — forbid all downloads. If the
  GGUF file or embedding model is not already cached, the run fails immediately
  instead of hanging on a network request.
- `EMPATHYRAG_DEVICE=cpu|cuda` — affects sentence-transformers/BERTScore only.

The frozen 3B Q4_K_M model has SHA-256
`626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
`load_llm_gguf` and `00_setup.py` verify it; override with `GGUF_SHA256` only
when intentionally replacing the model.

### Run metadata and checkpoints

Every script that produces a result calls `run_logging.RunContext`. Next to the
output it writes a `run.log` and a JSON manifest containing:

- run ID, UTC start/finish time, command line, seeds;
- Python/platform, git commit/dirty flag, and exact package versions;
- a JSON-safe snapshot of the experiment-relevant `config.py` settings;
- SHA-256 hashes of the system/context/citation prompt blocks and of every corpus
  and test-set file used;
- output paths, row/scenario counts, and a failure record if the run raises.

Manifest names: `evaluation_manifest_<run_id>.json` (04),
`data_preparation_run.json` (01), `knowledge_base_run.json` (02), `run.json`
(07), `merge_manifest_<run_id>.json` (08).

Long CPU runs are resumable:

```powershell
python 04_evaluation.py --resume          # continue evaluation_checkpoint.csv
python 04_evaluation.py --force           # discard the checkpoint and regenerate
python 07_rag_evaluation.py --resume --run-dir results/rag_eval_core/<stamp>
python 07_rag_evaluation.py --force  --run-dir results/rag_eval_core/<stamp>
```

`04_evaluation_extended.py` writes to `data/processed/evaluation_extended` by
default, so it cannot overwrite the main automatic results, and forwards
`--resume`/`--force`. `08_merge_rag_responses.py` refuses to overwrite an
existing merged CSV unless `--force` is passed.

## Quick Start

1. Run `setup_local.bat`, or follow the manual commands above, then verify:

```powershell
.\.venv\Scripts\python.exe 00_setup.py
```

2. Build the corpus and both indexes:

```powershell
.\.venv\Scripts\python.exe 01_data_preparation.py
.\.venv\Scripts\python.exe 01b_build_test_set.py   # if the test set is missing
.\.venv\Scripts\python.exe 02_knowledge_base.py
```

3. Smoke-test generation, then run the RAG evaluation:

```powershell
.\.venv\Scripts\python.exe 03_rag_pipeline.py
.\.venv\Scripts\python.exe 07_rag_evaluation.py --retrieval-only
.\.venv\Scripts\python.exe 07_rag_evaluation.py --limit 4 --seeds 42 --conditions rag baseline placebo oracle rag_k1 rag_k8
# pilot scope: powered core + descriptive diagnostics
.\.venv\Scripts\python.exe 07_rag_evaluation.py --seeds 42 43 44 --conditions rag baseline --output-dir results/rag_eval_core
.\.venv\Scripts\python.exe 07_rag_evaluation.py --seeds 42 --conditions placebo oracle rag_k1 rag_k8 --output-dir results/rag_eval_diagnostics
.\.venv\Scripts\python.exe 08_merge_rag_responses.py results/rag_eval_core/<stamp>/responses.csv results/rag_eval_diagnostics/<stamp>/responses.csv --output results/rag_eval_final/merged_responses.csv
.\.venv\Scripts\python.exe 07_rag_evaluation.py --analyze-only results/rag_eval_final/merged_responses.csv --output-dir results/rag_eval_final
.\.venv\Scripts\python.exe 04_evaluation.py
```

4. `05_web_demo.py` launches the Gradio interface on localhost:7860. The privacy
   notice is shown above the chat. RAG replies end with a citation footer containing source
   titles and http(s) links; **Blind mode** hides the footer and omits the
   condition from exports. Chat requests are serialised
   (`concurrency_limit=1` plus an in-process lock) because llama.cpp contexts are
   not thread-safe. Errors shown in the UI are generic; details go to the server
   console. The **Export session** button writes an anonymous JSON transcript to
   `results/demo_sessions/` for human evaluation; chats are not saved otherwise.

5. For the thesis comparison, run the human evaluation separately:
   `06_human_evaluation.py generate`, then `build --raters 3`, and finally
   `analyze` after the blinded ratings are complete. The pre-specified measures
   and analysis plan are in `HUMAN_EVALUATION_PROTOCOL.md`.

6. Run the full test suite with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

PubMed retrieval is network-dependent and rate-limited. To guarantee a stable,
reproducible evidence set, curate 50–100 sources in
`data/pubmed_articles/curated_sources.csv`; the pipeline will use that list
instead of the targeted search.

## Statistical policy

- Multiple seeds (default `42, 43, 44`) and scenario-level paired observations.
  Seeds are averaged **within scenario** before inference, so the scenario is
  the independent unit and seed correlation is not counted as extra sample size.
- Effect sizes (Cohen's d / paired dz) with 95% bootstrap confidence intervals.
- **Two-sided** paired tests only; one-sided Wilcoxon is not used without a
  pre-registered directional hypothesis.
- Holm correction within each comparison family.
- Mixed-effects models with a random intercept for scenario
  (`statsmodels`), reported alongside the paired tests.
- Power analysis / minimum detectable effect for the achieved sample size.
- The automatic sample is capped by `AUTO_EVAL_MAX_SCENARIOS`; the human
  evaluation protocol defines the primary sample and stopping rule.

## Crisis Safety

Both the RAG and baseline arms pass through the same rule-based safety layer in
`safety.py`:

- pre-generation detection of direct and indirect crisis language, English and
  Polish paraphrases, common obfuscations, third-party risk, and escalation
  across recent conversation turns;
- category-aware responses (suicide/self-harm, overdose/medical emergency,
  third-party risk, violence, domestic violence/abuse, postpartum);
- a post-generation filter that blocks method instructions, pro-suicide or
  pro-self-harm content, unsafe medication advice, diagnosis, shaming, false
  confidentiality promises, and crisis responses that omit resources.

Crisis resources shown to users include **112** (EU emergency), **988** (US),
**116 123** (ITAKA, Poland, and Samaritans, UK/IE), **116 111** (children and
young people in Poland), **800 70 2222** (Centrum Wsparcia), **800 120 002**
(Niebieska Linia), **1-800-222-1222** (US Poison Control), and
<https://findahelpline.com>. The detector is a research aid, not a validated
clinical instrument; false negatives remain a documented limitation.

## Limitations

- **Pilot evidence only.** The automatic results are debug artefacts from 51
  scenarios. The core comparison has three seeds, but several diagnostics use
  one seed. The observed empathy-marker effect would need roughly 124 scenarios
  for adequate power, so non-significance must not be read as equivalence.
- **Model quality.** Qwen2.5-3B-Instruct Q4_K_M runs on the CPU. Quantisation and
  the small parameter count limit reasoning, factual precision, and long-context
  use compared with larger or uncompressed models.
- **Retrieval coverage is incomplete.** At k = 8, RAG context recall is 0.216
  versus 0.601 for the oracle context. Better retrieval, not only a better
  generator, is required before RAG can claim comprehensive evidence use.
- **Automatic metrics are lexical proxies.** Groundedness, faithfulness, citation
  scores, context precision/recall, and answer relevance use word overlap and
  hand-written vocabularies. They are not NLI or clinician judgements and can
  reward paraphrase or penalise correct synthesis. BERTScore is a similarity
  measure, not an empathy measure.
- **Corpus scope.** Empathetic Dialogues is sampled to 960 dialogues rather than
  the full ~25k corpus. The style index is a diagnostic and is off in the default
  RAG arm. PubMed coverage is 80 curated records and may not represent the
  clinical literature.
- **Language and culture.** The indexed data and prompts are English. Crisis
  detection includes Polish paraphrases and Polish resources, but the generator
  and evaluation are not validated for Polish or other languages.
- **Safety is rule-based.** The pre- and post-generation filters are research
  aids, not a validated clinical instrument. False negatives and false positives
  are possible, including indirect crisis language, sarcasm, metaphor, and
  medication questions. The system must not be presented as a crisis service.
- **No clinical validation.** There is no clinician adjudication, no patient
  outcome study, and no regulatory approval. The human-evaluation protocol has
  not yet produced the primary thesis sample.
- **Platform-specific workarounds.** The GGUF loader disables mmap on Windows,
  and `config.py` imports torch before transformers/sentence-transformers to
  avoid a native crash in this environment. These details may not transfer to
  other platforms and are documented rather than hidden.

## Ethics

- **Not a medical device.** The system provides supportive conversation and
  evidence citations, not diagnosis, treatment, or emergency care. Every session
  must route crisis language to human resources and encourage contacting
  emergency services when there is immediate danger.
- **Informed consent and privacy.** The demo displays a privacy and research-use
  notice and explains that it is a research prototype. Users are asked not to
  enter names, addresses, or other identifying information. Chats are not saved
  automatically; an explicit **Export session** action writes a local,
  anonymous JSON transcript. Exported files are git-ignored and must be handled
  as research data.
- **Human evaluation.** Any study with human raters or participants requires
  ethics approval, a debrief, a right to withdraw, and secure storage. Blind
  packets should omit the condition and source footers; raters should be trained
  on the pre-specified scales and instructed not to infer the arm.
- **Bias and fairness.** The source corpora are English-language and
  predominantly Western. Demographic representation is unknown or incomplete.
  Performance and safety may differ across genders, cultures, ages, and
  communication styles; subgroup claims require targeted evaluation.
- **Over-reliance and sycophancy.** Empathetic phrasing can make unsupported
  advice feel authoritative. The UI must keep the disclaimer visible, cite
  sources, and avoid confident diagnosis or medication instructions.
- **Data minimisation.** Do not commit transcripts, model outputs containing
  personal details, `.env` files, or downloaded corpora. `data/`, `models/`,
  `results/`, `.env`, and logs are ignored by git.

## Licences and data use

The project code has **no separate LICENSE file** yet. It is a thesis prototype
made available for examination and research review; no permission is granted for
clinical deployment or commercial use. Add an explicit code licence before
publishing or redistributing the repository.

Third-party components:

| Component | Licence |
|---|---|
| Qwen2.5-3B-Instruct / GGUF | Apache-2.0 |
| sentence-transformers/all-MiniLM-L6-v2 | Apache-2.0 |
| LangChain packages, ChromaDB, Gradio, datasets | MIT / Apache-2.0 (per package) |
| llama-cpp-python | MIT |
| PyTorch | BSD-3-Clause |
| NumPy, pandas, SciPy, statsmodels, seaborn | BSD-3-Clause |
| BERTScore | MIT |

Corpus licences are recorded per document in `all_documents.csv` and
`data_quality_report.json`:

| Source | Licence / use |
|---|---|
| Mental Health FAQ | MIT (per source metadata) |
| Empathetic Dialogues | CC BY-NC 4.0 — non-commercial use; attribution required |
| CounselChat | Dataset card states no licence; treat as research-use only and do not redistribute |
| PubMed / PMC | Per-record: CC BY, CC BY-NC, publisher copyright/all rights reserved, or “not stated”; fetch from NCBI and comply with each record |

`data/` and `models/` are git-ignored, so the repository does not redistribute
the corpus or model weights. Users are responsible for obtaining the data from
the original sources and honouring the applicable licences, attribution, and
text-mining terms.

## Disclaimer

This system is designed for educational and research purposes only. It is NOT a substitute for professional mental health care. If you are experiencing a mental health crisis, please contact a professional or call a crisis helpline.
