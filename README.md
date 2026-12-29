# Depth-Adaptive Continual Model Merging (`DAC-Merge` & `DAC-Budget`)

Training-free, data-free continual model merging for sequential **CLIP-ViT** task streams, built on top of [FusionBench](https://github.com/tanganke/fusion_bench) and reproducing **OPCM** (Tang et al., NeurIPS 2025). This repository contains my M.Tech ML research code, ablations, negative hypotheses, memory measurements, and paper-ready tables/figures.

## Stack

- Python and PyTorch (SVD-based orthogonal weight projection)
- CLIP-ViT backbones (`ViT-B/32`, `ViT-B/16`, `ViT-L/14`)
- [Hydra](https://hydra.cc/) configuration management
- [FusionBench](https://github.com/tanganke/fusion_bench) (`CLIPModelPool`, `TaskPool`)
- Matplotlib / Pandas / NumPy for result tables and ablation figures

## Key Contributions

- **OPCM Reproduction:** Reproduces Tang et al. (NeurIPS 2025) on `ViT-B/32` across 8 tasks and 5 task orderings (`75.3 ± 0.4` vs paper `75.5 ± 0.5`; BWT `-6.2 ± 1.1` vs `-6.3 ± 1.1`).
- **`DAC-Merge` (`DACMergeForCLIP`):** Adds two linear depth-dependent schedules over normalized layer depth $f = l / (L - 1)$:
  - **Depth-down protection** $\alpha(l)$: `0.7 -> 0.3` (protects more subspace energy in early layers, frees capacity in late layers).
  - **Depth-scaled update strength** $s(l)$: `1.2 -> 2.4` (amplifies task-specific updates in deeper layers).
- **`DAC-Budget` (`DACBudgetForCLIP`):** Replaces global norm-matching with automatic **per-layer** or **per-parameter** norm budgets.
- **Additional Explored Variants:** `CapMerge`, `DAC3Merge`, `P2Mem`, `SyMerge`, and depth-aware `NUFILT` (`da_null`, `da_lam`, `da_both`).
- **Diagnostic Logging & Negative Results:** Saves per-step, per-layer `alpha_used`, `scale_used`, `rank_used`, and `removed_fraction` to `diagnostics.json`, and documents rejected hypotheses honestly.
- **Constant Memory Overhead:** Measures only `0.0001 MB` extra state over `20` sequential `ViT-B/32` tasks (`87.46M` params, `333.6 MB` fp32).

## Architecture

### System overview

![DAC-Merge and DAC-Budget Architecture](docs/diagrams/dac-merge-architecture.svg)

Task models are loaded one at a time through FusionBench's `CLIPModelPool`, merged in place with zero training data, and evaluated for average accuracy (ACC) and backward transfer (BWT) across multiple task orderings.

### Per-layer depth-adaptive projection flow

![Per-Layer Depth-Adaptive Projection Flow](docs/diagrams/dac-layer-merge-flow.svg)

At each linear layer, `DACMergeForCLIP.merge_linear_weights()` computes the SVD of the cumulative merged update `prev`, determines the rank cutoff from `alpha(l)`, zeros the diagonal and top-`split_rank` block to reduce task interference, scales by `s(l)`, and rescales using either a global budget (`DAC-Merge`) or grouped layer/tensor budgets (`DAC-Budget`).

### Experiment and artifact pipeline

![Research Evaluation and Ablation Pipeline](docs/diagrams/experiment-pipeline.svg)

Hydra configs under `config/method/opcm/` drive batch runs (`make_jobs*.sh`, `run_baselines.sh`), and standalone Python scripts (`make_paper_results.py`, `measure_memory.py`, `analyze_flaws.py`, `make_figures.py`) regenerate tables `T1–T14` and figures `F1–F10`.

## Results

### 1. Baseline Reproduction (`ViT-B/32`, 8 tasks, 5 orders — `T1`)

| Method | Paper ACC | Our ACC | Paper BWT | Our BWT |
|---|---:|---:|---:|---:|
| OPCM (NeurIPS 2025) | 75.5 ± 0.5 | 75.3 ± 0.4 | -6.3 ± 1.1 | -6.2 ± 1.1 |
| Continual Task Arithmetic | 67.5 ± 0.0 | 67.6 ± 0.0 | -9.6 ± 1.5 | -9.6 ± 1.3 |
| Weight Averaging | 66.3 ± 0.0 | 66.3 ± 0.0 | -11.5 ± 2.2 | -12.2 ± 1.3 |
| Continual TIES-Merging | 49.0 ± 10.2 | 49.5 ± 5.7 | -15.3 ± 8.0 | -14.5 ± 6.1 |

### 2. Full Ablation & Rejected Hypotheses (`ViT-B/32`, 8 tasks — `T10`)

| Group | Variant | Gain vs OPCM | BWT | Orders |
|---|---|---:|---:|---:|
| Protection | Depth-down `α 0.7 -> 0.3` | **+0.30** | -6.2 | 5 |
| Protection | Depth-up `α 0.3 -> 0.7` | -0.67 | -5.8 | 3 |
| Strength | Uniform `×1.4` / `×2.0` | +1.45 / +1.74 | -6.8 / -8.1 | 3 |
| Strength | Late layers `1.4 -> 1.8` | +2.19 | -7.2 | 3 |
| **Combined** | **DAC-Merge (`α 0.7->0.3`, `s 1.2->2.4`)** | **+2.89** | -7.5 | 3 |
| Budget | Per-layer budget (auto) | +0.65 | **-5.0** | 3 |
| Budget | Per-layer budget + depth-down | +0.79 | **-5.0** | 3 |
| Component B | DAC + LayerNorm pretrained | **+3.66** | -7.0 | 2 |
| Rejected | Reintroduce aligned overlap | -4.11 | -6.9 | 5 |
| Rejected | Retention floor `0.95` | -1.61 | -7.4 | 3 |
| Rejected | Overlap-adaptive `α` | -0.67 | -6.2 | 5 |

### 3. Literature Comparison (Data-Free / Training-Free vs Optimization — `T11`)

| Method | Venue | Requires | B/32-8 | B/32-14 | B/32-20 | B/16-8 |
|---|---|---|---:|---:|---:|---:|
| OPCM | NeurIPS 2025 | Nothing | 75.5 | 71.9 | 65.7 | 81.8 |
| **DAC-Merge (Ours)** | Thesis | **Nothing** | **78.2** | **74.8** | **68.4** | **82.1** |
| ODE-M | arXiv 2026 | Calibration data | 79.6 | 74.1 | 67.1 | - |
| NUFILT | ICLR 2026 | Optimization | 83.6 | 78.0 | 71.0 | 87.3 |

### 4. Measured Extra Memory at 20 Tasks (`ViT-B/32`, `87.46M` params / `333.6 MB` fp32 — `T14`)

| Strategy | Extra Memory @ 20 Tasks |
|---|---:|
| OPCM / **DAC-Merge** | **0.0001 MB** |
| LoRA `r=16` | 70.6 MB |
| TALL masks | 202.5 MB |
| LoRA `r=64` | 273.2 MB |
| Storing all 20 checkpoints | 6,672 MB |

### Key Figures (`results/paper/figs/`)

![Tradeoff](results/paper/figs/F8_tradeoff.png)
![Memory Growth](results/paper/figs/F10_memory_growth.png)

## Repository Structure

```text
cmm-depth-adaptive/
├── fusion_bench/method/opcm/   # OPCM + DAC-Merge, DAC-Budget, DAC3Merge, CapMerge, P2Mem, SyMerge
├── config/method/opcm/         # Hydra configs for baselines and all proposed variants
├── examples/opcm/              # Shell runners and baseline result CSVs (vit-b-16/32, vit-l-14)
├── results/paper/
│   ├── tables/                 # T1–T14 Markdown, CSV, and JSON result tables
│   └── figs/                   # F1–F10 publication figures (PNG + PDF)
├── docs/diagrams/              # PlantUML sources (.puml) and rendered SVGs
├── make_paper_results.py       # Regenerates slide/paper tables and figures
├── measure_memory.py           # Measures extra memory vs LoRA/TALL/full storage
└── analyze_flaws.py            # Per-layer and per-step diagnostic analysis
```

## How to Run

```bash
pip install -e .

# Run baselines and experiments (see examples/opcm/ and make_jobs*.sh)
bash run_baselines.sh

# Regenerate tables and figures from saved logs
python3 make_paper_results.py
python3 measure_memory.py
```

## Scope & Acknowledgements

- Built on top of **[FusionBench](https://github.com/tanganke/fusion_bench)** by Anke Tang et al. Upstream benchmark utilities and commit history originate from FusionBench; my thesis additions live in `fusion_bench/method/opcm/{dacmerge,dacbudget,dac3merge,capmerge,p2mem,symerge}.py`, `config/method/opcm/`, `results/paper/`, and the root analysis/job scripts.
- Larger settings (`B/16-14/20`, `L/14-8/14/20`) are marked as running/in-progress in `T11_literature_comparison.md`.
- Planned extensions: completing the full `B/16` and `L/14` multi-order sweeps and packaging the thesis method as a standalone minimal package.
