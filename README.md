# FL-DermaBench

Code, client partitions and per-run results for the paper
*Benchmarking federated skin lesion classification against centralized training with FL-DermaBench*.

FL-DermaBench trains a MedMNIST v2 ResNet-18 on DermaMNIST (28×28) with simulated federated clients
(IID or Dirichlet non-IID partitions, K = 4, 8 or 16 clients) under seeded, method-independent client
interruptions, and compares FedAvg, FedProx, SCAFFOLD and FedNova with a published and a matched
centralized reference.

## Contents

| Path | What it is |
|---|---|
| `FedREF_DermaMNIST_revised.ipynb` | All training and evaluation code (centralized, FedAvg, FedProx, SCAFFOLD, FedNova), re-evaluation (Step 8) and statistics (Step 9). Every run is resumable from its per-round checkpoint. |
| `scripts/run_cells.py` | Runs selected notebook cells in one process (used for Step 8, the full re-evaluation: cells `1 2 3 4 6 8 14 15 17 24 31`). |
| `scripts/run_queue*.py` | Job queues used to train the runs on several parallel GPU workers (each loads the notebook's definitions). |
| `scripts/make_tables.py` | Generates every results table of the paper (LaTeX) from `results/runs_full.csv`. |
| `scripts/make_figures.py`, `make_fig2.py`, `make_fig3.py`, `make_fig_k.py` | Generate the figures. |
| `splits/` | The client partitions (training and local-evaluation indices into the official DermaMNIST training split) for every partition, K and seed. |
| `results/runs_full.csv` | One row per finished run: configuration and all test metrics (overall, melanoma, per-site summaries). |
| `results/per_class.csv`, `results/site_metrics.csv` | Per-diagnosis and per-client metrics of every run. |

## Reproducing

```bash
pip install -r requirements.txt
# 1) train: open the notebook and run Steps 1-7, or use the queue scripts (resumable; finished runs are skipped)
python scripts/run_queue_v3.py FedREF_DermaMNIST_revised.ipynb <PROJECT_PARENT> 0 1
# 2) re-evaluate every finished run and write runs_full.csv / per_class.csv / site_metrics.csv
python scripts/run_cells.py FedREF_DermaMNIST_revised.ipynb <PROJECT_PARENT> 1 2 3 4 6 8 14 15 17 24 31
# 3) tables and figures
python scripts/make_tables.py results/runs_full.csv tables 42,43,44,45,46
python scripts/make_figures.py <PROJECT_PARENT>/FedREF-Med/checkpoints_derma figures 42,43,44,45,46
python scripts/make_fig_k.py results/runs_full.csv figures/fig-k-scaling.png
```

`<PROJECT_PARENT>` is the folder that contains `FedREF-Med/`; DermaMNIST is downloaded there by the
`medmnist` package on first use. To reuse the published partitions, copy `splits/*.json` into
`FedREF-Med/checkpoints_derma/` before training.

## Seeds, determinism and hardware

Seeds 42-46. Python, NumPy, PyTorch and CUDA generators are seeded from the run seed; the interruption
schedule is drawn from a generator seeded by (seed, round), so every method sees the same interruptions.
GPU kernels are not bit-for-bit deterministic, so rerunning a configuration reproduces the results up to
small run-to-run differences. Seeds 42-44 of the main study were run on an NVIDIA T4 (Google Colab), all
other runs on an NVIDIA RTX 4060 Laptop GPU.

## Data licence

DermaMNIST is part of MedMNIST v2 (Yang et al., Scientific Data 2023) and is derived from HAM10000
(Tschandl et al., Scientific Data 2018); see the MedMNIST website for its licence terms.
