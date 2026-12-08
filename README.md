# RecVectorSearch

BKMS2 (Fall 2026) term project, Team 1. **Multi-Page Recommendation Retrieval.**
Proposal: [docs/proposal.pdf](docs/proposal.pdf) · 한국어: [README-kor.md](README-kor.md)

A user scrolls through pages of recommendations, and items already shown must not appear again.
At the same result quality, which retrieval strategy costs the least over a session?

- 10 items per page, up to 20 pages. User and item vectors stay fixed during a session.
- Excluded at every page: the user's training interactions and items already shown in the session.
  Ground truth for a page is the exact top-10 among items not yet shown.
- Strategies: ANN re-search every page, ANN once + cache, ANN prefetch B pages + refill,
  exact every page, exact once + cache.
- Index: faiss HNSW (M=32, efConstruction=200), inner product vs L2-reduced, efSearch sweep. Exact is `IndexFlatIP`.
- Model: BPR matrix factorization, 64 dims + item bias (65-dim vectors).
- Data: Amazon 2023 5-core, leave-one-out split. Video_Games (25.6k items), Beauty_and_Personal_Care (207.6k),
  Books (494.9k).

## Repository layout

| Path | Contents |
|------|----------|
| `scripts/` | Entry points. Run from the repo root as `python scripts/<name>.py` |
| `src/recvec/session.py` | Shared code: data loading, indexes, session runner, ground truth, metrics |
| `setup/` | Environment build, data / embedding / model download, conda env name (`env.sh`), `requirements.lock` |
| `submit/slurm/` | Job scripts for `sbatch` |
| `submit/bash/` | The same job scripts for a plain shell, one for each file in `submit/slurm/` |
| `results/` | Logs per RQ and for training, summary tables and figures copied from runs, grouped by RQ |
| `docs/` | Proposal |
| `data/`, `outputs/`, `logs/` | Data, raw run outputs, job logs. Not tracked by git |
| `etc/` | Earlier material, not used by the current pipeline |

## Setup

### 1. Environment

```bash
bash setup/build_env.sh     # creates conda env `bkms` (Python 3.11), installs this repo in editable mode
conda activate bkms
```

`build_env.sh` installs `torch==2.6.0` built for CUDA 12.4 first, then the rest (`numpy`, `pandas`, `scipy`,
`faiss-cpu`, `tqdm`, `matplotlib`). Exact versions used for the reported runs are in `setup/requirements.lock`.

### 2. Data

```bash
bash setup/download_data.sh                  # all three categories
bash setup/download_data.sh Video_Games      # or only some
```

Files go to `data/5core/<Category>.{train,valid,test}.jsonl`
(from Hugging Face `yufan/amazon2023-user-interactions`, `last_out/`).
Files already present are skipped, and interrupted downloads resume.

### 3. Trained models (optional, skips E0)

Training takes about 3 hours on one RTX A6000 (Books alone 2 h 23 min). The trained models are attached to the
GitHub Release `bpr64_adam_s42`:

```bash
bash setup/download_embeddings.sh            # data/embeddings/<Category>_bpr64_adam_s42_{U,V}.npy, read by E1 and E3
bash setup/download_weights.sh               # data/weights/<Category>_bpr64_adam_s42.pt, the BPR checkpoints
```

Both take category names like `download_data.sh`. With the embeddings in place, start from E1.
Each checkpoint is the `checkpoints/bpr.pt` of its E0 run: `{state_dict, lr, reg, epochs}`.

## Adapting to your environment

**Conda env.** Set the env name in `setup/env.sh`, which every job script sources:

```bash
CONDA_ENV="${CONDA_ENV:-bkms}"     # the env built by setup/build_env.sh
```

The scripts find conda with `conda info --base`, so `conda` must be on `PATH` (it is after `conda init`).
You can also pass the env per run: `CONDA_ENV=bkms bash submit/bash/exp0_train.sh Video_Games`.
`CONDA_ENV` is empty in the repo, so a job stops with a message until it is set.

**Slurm.** Each script in `submit/slurm/` has `#SBATCH` lines set for our cluster. Change these to match yours:

| Line | Ours | Notes |
|------|------|-------|
| `--partition` | `gpu` | |
| `--nodelist` | `n02` | All timing runs used one fixed node. Remove the line or pick your own node |
| `--gres=gpu:1` | training only | Retrieval and analysis jobs use CPU only |
| `--cpus-per-task` | 2 (training, analysis), 8 (retrieval) | Retrieval builds the index with 8 threads, then searches with 1 |

Logs go to `logs/<jobid>_<jobname>_{out,error}.log`, outputs to `outputs/<jobid>/<Category>/`.

**CUDA.** Only training uses the GPU. Our nodes have driver 550 (CUDA 12.4), so `build_env.sh` installs the cu124
build of torch. With a different driver, change the torch line in `setup/build_env.sh`
(see https://pytorch.org/get-started/locally/).

**Without Slurm.** Use `submit/bash/` instead of `submit/slurm/`. Each file in `submit/bash/` takes the same arguments and runs the same
command as its `submit/slurm/` counterpart, in the current shell. Output goes to `outputs/local_<time>/`
(or `outputs/$JOB_ID/` if `JOB_ID` is set); logs go to `logs/` and also to the terminal.
You can also call the Python scripts directly (see "Running").

**torch and faiss.** Do not import both in one process (segfaults or hangs on macOS).
Training uses only torch, retrieval only faiss, analysis only pandas.

## Running

Run from the repo root. Steps in order:

| Step | What it does | Job script | Python script |
|------|--------------|------------|---------------|
| E0 | Train BPR: tune lr × reg on valid, refit on train+valid, test HR@10, save embeddings | `exp0_train.sh` | `exp0_train.py` |
| E1 | RQ1/RQ2: inner product vs L2-reduced HNSW × efSearch, B=1 and B=20, plus exact | `exp1_geometry.sh` | `exp1_geometry.py` |
| E2 | RQ1: quality by page depth. No run of its own: computed from the E1 output | — | — |
| E3 | RQ3: prefetch size B ∈ {1,2,4,5,10,20} × efSearch, L2-reduced HNSW plus exact | `exp3_prefetch.sh` | `exp3_prefetch.py` |
| E4 | RQ3/RQ4: per strategy, the smallest efSearch reaching a quality level; cumulative cost, crossover page, expected cost | `exp4_cost.sh` | `exp4_cost.py` |
| E5 | Keep the first fetch accurate (L2: the ef E4 picked for quality 0.99, IP: 1024) and lower efSearch on refills only, L2 and IP HNSW; HR, score ratio and cost vs the unchanged config | `exp5_page_ef.sh` | `exp5_page_ef.py` |
| — | Gather E1, E3 and E4 into `results/` by RQ and write the node specs to `results/hardware.md` | `collect_results.sh` | `collect_results.py` |

To run E1 → E3 → E4 → E5 → `results/` in one go, with the embeddings already in place (E0 or `setup/download_embeddings.sh`):

```bash
bash submit/slurm/run_all.sh    # submits the four jobs, each starting after the previous one succeeds
bash submit/bash/run_all.sh     # without Slurm: runs them one after another in this shell
```

E4 then analyzes only the E3 run, E5 reads its ef from that E4 output, and `collect_results` rebuilds
`results/rq1_page_depth/` to `rq5_page_ef/`, `sources.csv` and the generated part of `hardware.md` from these runs. Each E0, E1, E3 and E5 run writes the
node specs and library versions it ran with to `outputs/<jobid>/hardware.txt` (`setup/record_hardware.sh`).

To run the steps one by one instead, run the job scripts in order, each after the previous one has finished.
No arguments are needed:

```bash
sbatch submit/slurm/exp0_train.sh       # or: bash submit/bash/exp0_train.sh   (skip if you downloaded the models)
sbatch submit/slurm/exp1_geometry.sh
sbatch submit/slurm/exp3_prefetch.sh
sbatch submit/slurm/exp4_cost.sh
sbatch submit/slurm/exp5_page_ef.sh outputs/<E3 jobid>
sbatch submit/slurm/collect_results.sh outputs/<E1 jobid> outputs/<E3 jobid> outputs/<E5 jobid>
```

- E0, E1 and E3 run all three categories one after another in one job, writing to `outputs/<jobid>/<Category>/`.
  Pass category names to run only some: `sbatch submit/slurm/exp1_geometry.sh Books`.
- E4 finds every run under `outputs/` that has `sessions.csv.gz` and no `quality_<q>/` yet, and analyzes it at
  quality 0.95 and 0.99 (`QUALITIES="0.95 0.99"`). Pass run folders to analyze only those:
  `sbatch submit/slurm/exp4_cost.sh outputs/<jobid>/Books`. Start E4 only after E1 and E3 have finished.
- Run one job at a time on the timing node, so that searches do not compete for the CPU.
- The Python scripts take one category: `python scripts/exp1_geometry.py Books --out outputs/<name>`.

E0 needs a GPU. E1 and E3 read the embeddings E0 wrote to `data/embeddings/<Category>_bpr64_adam_s42_{U,V}.npy`.
Quality is the mean cumulative overlap@200 with the exact ranking after 20 pages.

Wall time on our node (AMD EPYC 7543, RTX A6000):

| Step | Video_Games | Beauty | Books |
|------|-------------|--------|-------|
| E0 | 3 min | 51 min | 2 h 23 min |
| E1 | 3 min | 6 min | 10 min |
| E4 | < 1 min | < 1 min | < 1 min |

E1, E3 and E4 were also run on one node of the GSDS cluster (AMD EPYC 7502), and the E1, E3 and E4 numbers in
`results/` come from those runs (`results/hardware.md`). Wall time there:

| Step | Video_Games | Beauty | Books |
|------|-------------|--------|-------|
| E1 | 4 min | 8 min | 14 min |
| E3 | 13 min | 19 min | 32 min |
| E4 | < 1 min | < 1 min | < 1 min |

**Legacy.** `scripts/pilot_check.py` and `scripts/pilot_pagination.py` are the pilot runs from the proposal.
They are not part of the pipeline above and write embeddings under a different name.

## Results

Each run writes to `outputs/<jobid>/<Category>/` (runs before the rename used `outputs/<jobid>/`):

| File | Contents |
|------|----------|
| `config.yml` | Settings of the run; the first line describes the experiment |
| `results.csv`, `curve.csv`, `train_curve.png` | E0: valid/test HR@10 per lr × reg, per-epoch loss and HR, and their plot |
| `checkpoints/bpr.pt` | E0: trained weights |
| `summary.csv` | E1/E3: one row per (geometry, B, efSearch): overlap, score ratio, HR, session time, ndis, under-filled pages (E3 also: first-page time, session memory) |
| `sessions.csv.gz` | E1/E3: one row per (config, user, page). Raw data |
| `*.png` | E1/E3: overlap by page, quality vs efSearch, quality vs session time |
| `quality_<q>/` | cost: `picked.csv` (chosen configs), `cum_cost.csv`, `crossover.csv`, `expected_cost.csv`, `matched.csv`, `cum_cost.png` |

`results/` keeps what the report uses:

- `results/rq_log.md`: hypothesis, evaluation and status for each RQ, with the numbers and the run they came from
- `results/model/`: E0 tables and `train_log.md` (training runs, chosen hyperparameters, HR)
- `results/rq1_page_depth/`, `results/rq2_geometry/`: E1 tables and figures
- `results/rq3_crossover/`: E3 and E4 tables (picked configs, crossover, cumulative cost, matched pairs) and figures
- `results/rq4_strategy/`: expected cost per p, and `best_strategy.csv` (cheapest and runner-up per category, quality and p)
- `results/rq5_page_ef/`: E5 tables (per config HR, score ratio, paired difference vs baseline with CI, saving; picked config per B; expected cost) and figures
- `results/sources.csv`: the run and node each folder comes from
  Tables have a `category` column (and `quality_target` for E4); figure names end with the category.
- `results/hardware.md`: hardware and library versions. The part between the `collect_results` markers is generated;
  the rest is written by hand
