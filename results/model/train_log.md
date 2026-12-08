# Training log (E0)

One row per BPR training run: settings, chosen hyperparameters, HR, and whether it converged. Training ran on n02
(one RTX A6000; see `results/hardware.md`).

- Code: `scripts/exp0_train.py` (jobs: `submit/slurm/exp0_train.sh`, `submit/bash/exp0_train.sh`)
- Tables: `train_results.csv` (valid HR per category × lr × reg, final test HR), `train_curve.csv` (loss, valid HR and
  norms per epoch)
- Figure: `outputs/<jobid>/<Category>/train_curve.png` for each run (runs from 2026-12-08 on)
- Popularity HR is a diagnostic only (does BPR beat it?). It is not in the report.

| Date | Run | Category | Settings | valid HR@10 | test HR@10 | popularity valid HR@10 |
|------|-----|----------|----------|-------------|------------|------------------------|
| 2026-11-21 | 296340 | Beauty | batch 2048, lr {0.001, 0.005} × reg {0.001, 0.01, 0.05} → best lr 0.001 reg 0.01, 2 epochs | 0.0092 | 0.0089 | 0.0092 (not beaten) |
| 2026-11-21 | 296386 | Beauty | batch 8192, lr {0.0001, 0.0005} × reg {0.001, 0.01, 0.05} → best lr 0.0005 reg 0.05, 26 epochs | 0.0127 | 0.0123 | 0.0092 |
| 2026-11-22 | 296528 | Video_Games | same grid → best lr 0.0005 reg 0.05, 50 epochs | 0.0411 | 0.0399 | 0.0268 |
| 2026-11-22 | 296531 | Books | same grid → best lr 0.0005 reg 0.01, 46 epochs | 0.0243 | 0.0201 | 0.0065 |

- 296386: the best is at the edge of the grid (largest lr, largest reg).
- 296528 (Video_Games): all 6 combinations ran to the 50-epoch cap without early stopping, and the best is at the edge of
  the grid, so it may not have converged. Used as is, without retraining.
- 296531 (Books): only lr is at the edge.
- Embeddings `data/embeddings/Beauty_and_Personal_Care_bpr64_adam_s42_{U,V}.npy` come from 296386; weights are in
  `outputs/296386/checkpoints/bpr.pt`.
