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
| `results/` | Hypothesis/evaluation log per RQ, summary tables and figures copied from runs |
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
You can also pass the env per run: `CONDA_ENV=bkms bash submit/bash/e0_train.sh Video_Games`.
`CONDA_ENV` is empty in the repo, so a job stops with a message until it is set.

**Slurm.** Each script in `submit/slurm/` has `#SBATCH` lines set for our cluster. Change these to match yours:

| Line | Ours | Notes |
|------|------|-------|
| `--partition` | `gpu` | |
| `--nodelist` | `n02` | All timing runs used one fixed node. Remove the line or pick your own node |
| `--gres=gpu:1` | training only | Retrieval and analysis jobs use CPU only |
| `--cpus-per-task` | 2 (training, analysis), 8 (retrieval) | Retrieval builds the index with 8 threads, then searches with 1 |

Logs go to `logs/<jobid>_<jobname>_{out,error}.log`, outputs to `outputs/<jobid>/`.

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

| Step | What it does | Job script | Arguments |
|------|--------------|------------|-----------|
| E0 | Train BPR: tune lr × reg on valid, refit on train+valid, test HR@10, save embeddings | `e0_train.sh` | `<Category>` |
| E1 | RQ1/RQ2: inner product vs L2-reduced HNSW × efSearch, B=1 and B=20, plus exact | `e1_geometry.sh` | `<Category>` |
| E3 | RQ3: prefetch size B ∈ {1,2,4,5,10,20} × efSearch, L2-reduced HNSW plus exact | `e3_prefetch.sh` | `<Category>` |
| E4 | RQ3/RQ4: per strategy, the smallest efSearch reaching a quality level; cumulative cost, crossover page, expected cost | `e4_cost.sh` | `outputs/<E1 or E3 run> <quality>` |

```bash
sbatch submit/slurm/e0_train.sh Video_Games        # with Slurm
bash submit/bash/e0_train.sh Video_Games           # without Slurm
python scripts/train_bpr.py Video_Games      # or the Python script directly (cost: --quality <q>)
```

E0 needs a GPU. E1 and E3 read the embeddings E0 wrote to `data/embeddings/<Category>_bpr64_adam_s42_{U,V}.npy`.
Quality is the mean cumulative overlap@200 with the exact ranking after 20 pages.

`run_e3_e4.sh` runs E3 and then E4 at each quality level, for each category in turn
(default: all three, `QUALITIES="0.95 0.99"`). E0 embeddings must exist.

```bash
bash submit/slurm/run_e3_e4.sh [Category ...] # submits a chain of jobs; each starts after the previous one succeeds
bash submit/bash/run_e3_e4.sh [Category ...]  # runs the same steps one after another in the current shell
```

The chain keeps timing runs from overlapping on one node. If a Slurm job fails, the jobs after it stay pending
(`DependencyNeverSatisfied`); cancel them with `scancel`.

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

Each run writes to `outputs/<jobid>/`:

| File | Contents |
|------|----------|
| `config.yml` | Settings of the run; the first line describes the experiment |
| `results.csv`, `curve.csv` | E0: valid/test HR@10 per lr × reg, per-epoch loss and HR |
| `checkpoints/bpr.pt` | E0: trained weights |
| `summary.csv` | E1/E3: one row per (geometry, B, efSearch): overlap, score ratio, HR, session time, ndis, under-filled pages (E3 also: first-page time, session memory) |
| `sessions.csv.gz` | E1/E3: one row per (config, user, page). Raw data |
| `*.png` | E1/E3: overlap by page, quality vs efSearch, quality vs session time |
| `quality_<q>/` | cost: `picked.csv` (chosen configs), `cum_cost.csv`, `crossover.csv`, `expected_cost.csv`, `matched.csv`, `cum_cost.png` |

`results/` keeps what the report uses:

- `results/rq_log.md`: hypothesis, evaluation and status for each RQ, with the numbers and the run they came from
- `results/<category>/`: copies of the E0/E1/E3 summary tables, figures and cost tables (`quality_<q>/` from the E1 run, `e3_quality_<q>/` from the E3 run), with `sources.txt` naming the runs
- `results/hardware.md`: hardware and library versions
