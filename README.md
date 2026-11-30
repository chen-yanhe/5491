# Thoughts Augmented FunSearch for Online Bin Packing

**Authors**: CHEN Yanhe (72655889), REN Xiaoyang (72655515)  
**Repository**: https://github.com/chen-yanhe/5491

This repository contains the complete, self-contained codebase and experimental artifacts for investigating whether **structured strategy descriptions** ("strategy cards") help FunSearch discover better **1D online bin-packing heuristics** under a fixed total token budget.

## Research Overview

We compare three strictly controlled experimental arms under identical seed heuristics (`-(bins - item)`), 4-island FunSearch database, Boltzmann parent sampling, isolated subprocess evaluation, model settings (`deepseek-flash`, thinking disabled), 1-attempt error repair, and a fixed **500,000-token budget per run** (counting all input, output, and repair tokens across 5 search seeds per arm = 7.5M tokens total):

- **Arm A (Code-only)**: FunSearch-style evolutionary search outputting only `priority(item, bins)` code.
- **Arm B (Free-form description)**: Code paired with a free-form natural-language strategy description (≤ 80 words).
- **Arm C (Structured strategy card)**: Code paired with a structured strategy card (≤ 80 words) containing three fixed fields: `Packing rule`, `Change from parent`, and `Expected tradeoff`.

**Key Empirical Finding**: Under a fixed 500k-token budget (15 main runs = 4,891 LLM calls, 7,516,527 total tokens including repairs, ~\$3.76 USD), **Arm B** achieves the lowest mean bin count on both Weibull Test (`-0.781% ± 0.206%` vs. Best Fit) and Uniform (`-1.014% ± 0.374%`), compared with **Arm A** (`-0.552% ± 0.327%`) and **Arm C** (`-0.381% ± 0.356%`). Using the search seed (`n = 5`) as the experimental unit, the primary **C − B** contrast favors Arm B on Weibull Test (`+0.400%`, 95% bootstrap CI `[+0.134%, +0.627%]`, paired t-test `p = 0.044`; Uniform `p = 0.150`), whereas **B − A** (`-0.229%`, 95% CI `[-0.558%, +0.102%]`, `p = 0.296`) is not resolved at the seed level despite Arm B winning on 4/5 seeds. Natural-language planning eliminates repair waste (`99.9%` vs. `96.8%` first-try validity) and shortens generated code so net token overhead is <1%, while rigid 3-field structuring induces conservative incrementalism (`parent_code_sim = 0.426` vs. `0.340` in B) and 80-word schema truncation (`20.4%` vs. `6.6%`).

## Environment Setup

- **Python**: 3.10+ (tested on Python 3.14.6)
- **Hardware**: Standard laptop CPU (no GPU or model training required)

```bash
pip install -r requirements.txt
```

To re-run live LLM searches (Step 2), copy `.env.example` to `.env` and set your DeepSeek API key:

```bash
cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY=...
```

> **Security note**: API keys are read exclusively from environment variables (or a local `.env` file excluded by `.gitignore`) and are never committed to this repository.

## Repository Structure

```text
├── README.md                     # Setup and exact reproduction commands
├── requirements.txt              # Python dependencies
├── .env.example                  # Template for DeepSeek API credentials
├── src/
│   ├── config.py                 # Frozen hyperparameters, seeds, and seed heuristics
│   ├── datasets.py               # Disjoint Weibull (100/50/200), Uniform, and OR-Library loaders
│   ├── baselines.py              # Online bin-packing simulator, First Fit, Best Fit, L1 bound
│   ├── sandbox.py                # AST safety validation and process-isolated timed evaluator
│   ├── database.py               # FunSearch-style multi-island archive and parent sampler
│   ├── prompts.py                # Frozen A/B/C prompts, parsers, and 80-word retention policy
│   ├── llm_client.py             # DeepSeek HTTP client (thinking disabled) + offline MockLLMClient
│   ├── search.py                 # 500k-token budget controller with JSONL logging & resume
│   └── evaluation.py             # Validation selection, frozen test/generalization eval, bootstrap CIs
├── scripts/
│   ├── prepare_data.py           # Step 1: Generate/download datasets and compute baselines
│   ├── verify_api.py             # Optional: 1-call DeepSeek API & model version check
│   ├── run_search.py             # Step 2: Run controlled search experiments (live or --mock)
│   ├── check_progress.py         # Monitor live progress across JSONL logs
│   ├── evaluate_finalists.py     # Step 3: Select finalists, run frozen test eval & paired CIs
│   ├── make_figures.py           # Step 4: Generate report figures and Markdown tables
│   └── build_report.py           # Optional: Rebuild formatted DOCX/PDF report (requires LibreOffice)
├── tests/
│   └── test_pipeline.py          # Unit and integration tests
├── data/
│   ├── or_library/               # Downloaded official OR-Library binpack1..binpack4 text files
│   └── processed/                # Frozen .npz + .meta.json benchmark splits
├── results/
│   ├── runs/                     # Complete JSONL logs & summaries for all 15 main runs
│   ├── finalists/                # Saved 15 frozen finalists (A/B/C x 5 seeds)
│   ├── summaries/                # Baselines, val curves, test results, paired CIs, audit & tables
│   └── figures/                  # Publication-ready PDF and PNG figures
└── report/
    ├── final_report.docx         # Editable formatted final report
    └── final_report.pdf          # Final submitted PDF report (5 pages + references)
```

## Exact Reproduction Commands

All raw run logs (`results/runs/`), frozen finalists (`results/finalists/`), and processed datasets (`data/processed/`) are included so every number, table, and figure in the report can be reproduced **at zero API cost** on a fresh CPU machine via Steps 0, 1, 3, and 4.

### Step 0: Run Unit & Integration Tests (~7s)
```bash
pytest -v
```
Expected output: `6 passed`.

### Step 1: Prepare Disjoint Datasets & Baselines (~12s)
```bash
python scripts/prepare_data.py
```
Expected output: generates/verifies `weibull_search` (100×1,000, BF=420.900), `weibull_val` (50×1,000, BF=421.700), `weibull_test` (200×1,000, BF=421.290), `uniform_test` (100×1,000, BF=420.230), and `or_library_test` (80 official `binpack1`–`binpack4` instances, BF=197.762), saving `results/summaries/baselines.json`.

### Step 2: Re-run Evolutionary Search Experiments (Optional — requires `DEEPSEEK_API_KEY`)
- **Full 15 main runs (3 arms × 5 seeds × 500k tokens = 7.52M tokens; ~90 min wall time with 5 workers; ~\$3.76 USD)**:
```bash
python scripts/run_search.py --arms A B C --seeds 101 202 303 404 505 --budget 500000 --workers 5
```
- **Zero-cost offline mock verification (~70s)**:
```bash
python scripts/run_search.py --mock --arms A B C --seeds 101 202 --budget 6000 --workers 2 --output-dir results/mock_test/runs --no-resume
```

### Step 3: Reproduce Validation Selection, Frozen Test/Generalization Evaluation & Paired CIs (~15 min on CPU)
```bash
python scripts/evaluate_finalists.py
```
Expected output:
- `weibull_test`: Arm A `-0.552% ± 0.327%`, Arm B `-0.781% ± 0.206%`, Arm C `-0.381% ± 0.356%` (by-seed 95% CIs: `C - B = +0.400% [+0.134%, +0.627%]`, `p = 0.044`; `B - A = -0.229% [-0.558%, +0.102%]`, `p = 0.296`; by-instance 95% CIs: `C - B = +0.399% [+0.378%, +0.422%]`, `B - A = -0.228% [-0.248%, -0.208%]`)
- `uniform_test`: Arm A `-0.793% ± 0.598%`, Arm B `-1.014% ± 0.374%`, Arm C `-0.585% ± 0.571%`
- `or_library_test`: Arm A `-0.475% ± 0.367%`, Arm B `-0.516% ± 0.471%`, Arm C `-0.368% ± 0.337%`
- Writes `results/finalists/*.json`, `results/summaries/{val_curves,run_diagnostics,test_results,card_code_audit_sample}.json`.

### Step 4: Reproduce Report Figures & Summary Tables (~4s)
```bash
python scripts/make_figures.py
```
Expected output: writes `results/figures/fig1_val_curve.{pdf,png}`, `fig2_test_generalization.{pdf,png}`, `fig3_search_efficiency.{pdf,png}`, and `results/summaries/tables_summary.md`.

### Step 5 (Optional): Rebuild Formatted DOCX & PDF Report (~15s; requires LibreOffice)
```bash
python scripts/build_report.py
```
Set the `SOFFICE_EXE` environment variable if `soffice` is not on your system `PATH`. Expected output: regenerates `report/final_report.docx` and `report/final_report.pdf` (5 pages excluding references + page 6 references; A4, Times New Roman 12 pt, 2.5 cm margins).
