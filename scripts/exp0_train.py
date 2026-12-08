"""BPR on GPU, per category: tune lr x reg on valid, refit on train+valid, test HR@10, save embeddings.

usage: python scripts/exp0_train.py <category> [--out outputs/<jobid>]
Model, loss form, optimizer and init follow etc/Tutorial_RecSys_VectorSearch.ipynb (Step 3); reg value is tuned.
Id mapping matches recvec.session.load. torch only: no faiss in this process.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

DIM, BATCH, SEED, K = 64, 8192, 42, 10   # larger batch + lower lr: Beauty overfit within 1-2 epochs at 2048 / lr 1e-3
LRS = [0.0001, 0.0005]
REGS = [0.001, 0.01, 0.05]
EVAL_EVERY, PATIENCE, MAX_EPOCHS = 1, 3, 50
TAG = "bpr64_adam_s42"

ap = argparse.ArgumentParser()
ap.add_argument("category")
ap.add_argument("--data-dir", default="data/5core")
ap.add_argument("--out", default=f"outputs/{os.environ.get('SLURM_JOB_ID', 'local')}")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
emb = f"data/embeddings/{args.category}_{TAG}"

assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
print(f"torch {torch.__version__} (cuda {torch.version.cuda}) | {torch.cuda.get_device_name(0)}", flush=True)

with open(f"{args.out}/config.yml", "w") as f:
    f.write(f"# BPR (notebook model, Adam) on {args.category}: tune lr on valid, refit train+valid, test HR@{K}\n"
            f"category: {args.category}\nmodel: bpr, dim {DIM} + item bias\nregs: {REGS}\noptimizer: adam\n"
            f"batch: {BATCH}\nlrs: {LRS}\nearly_stopping: {{eval_every: {EVAL_EVERY}, patience: {PATIENCE}, "
            f"max_epochs: {MAX_EPOCHS}}}\nseed: {SEED}\nembeddings: {emb}_{{U,V}}.npy\n")

# ---------- data (same id mapping as recvec.session.load) ----------
d = {s: pd.read_json(f"{args.data_dir}/{args.category}.{s}.jsonl", lines=True) for s in ["train", "valid", "test"]}
fit = pd.concat([d["train"], d["valid"]])
user_ids = pd.Index(fit.user_id.unique()); item_ids = pd.Index(fit.parent_asin.unique())
n_users, n_items = len(user_ids), len(item_ids)


def pairs(df):
    u, i = user_ids.get_indexer(df.user_id), item_ids.get_indexer(df.parent_asin)
    keep = (u >= 0) & (i >= 0)
    return torch.as_tensor(u[keep], device=dev), torch.as_tensor(i[keep], device=dev)


train, valid, test, full = pairs(d["train"]), pairs(d["valid"]), pairs(d["test"]), pairs(fit)
print(f"== {args.category}: users {n_users:,}  items {n_items:,}  train {len(train[0]):,}  "
      f"valid {len(valid[0]):,}  test {len(test[0]):,}", flush=True)


def seen_index(u, i):
    """Sorted (user, item) keys for negative sampling, and CSR (crow, col) for masking in evaluation."""
    key = torch.sort(u * n_items + i).values
    crow = torch.zeros(n_users + 1, dtype=torch.long, device=dev)
    crow[1:] = torch.cumsum(torch.bincount(key // n_items, minlength=n_users), 0)
    return key, crow, key % n_items


class BPR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.user = torch.nn.Embedding(n_users, DIM)    # p_u
        self.item = torch.nn.Embedding(n_items, DIM)    # q_i
        self.bias = torch.nn.Embedding(n_items, 1)      # b_i
        torch.nn.init.normal_(self.user.weight, std=0.1)
        torch.nn.init.normal_(self.item.weight, std=0.1)
        torch.nn.init.zeros_(self.bias.weight)

    def score(self, u, i):
        return (self.user(u) * self.item(i)).sum(dim=-1) + self.bias(i).squeeze(-1)


def vectors(model):
    """(p_u, 1) and (q_i, b_i): the bias as one more dimension (notebook Step 3-2)."""
    with torch.no_grad():
        U = torch.cat([model.user.weight, torch.ones(n_users, 1, device=dev)], 1)
        V = torch.cat([model.item.weight, model.bias.weight], 1)
    return U, V


@torch.no_grad()
def hit_rate(U, V, target, seen):
    """HR@K of the held-out item over all items by score U @ V.T, excluding `seen` items; exact full ranking."""
    (tu, ti), (_, crow, col) = target, seen
    chunk = max(1, 2 ** 29 // n_items)
    hits = 0
    for s in range(0, len(tu), chunk):
        u, i = tu[s:s + chunk], ti[s:s + chunk]
        sc = U[u] @ V.T
        cnt = crow[u + 1] - crow[u]
        rows = torch.repeat_interleave(torch.arange(len(u), device=dev), cnt)
        pos = torch.repeat_interleave(crow[u] - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(len(rows), device=dev)
        sc[rows, col[pos]] = -torch.inf
        hits += (sc.topk(K, dim=1).indices == i[:, None]).any(1).sum().item()
    return hits / len(tu)


def train_bpr(data, seen, lr, reg, epochs, eval_target=None, eval_seen=None):
    """Notebook train_bpr on GPU. With eval_target: early stopping on HR@K every EVAL_EVERY epochs.
    Returns model, curve rows (epoch, bpr_loss, reg_loss, hr, user/item norm, bias mean/std), best epoch, best hr."""
    torch.manual_seed(SEED)
    model = BPR().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    (tu, ti), key = data, seen[0]
    n, curve, best, best_ep, bad = len(tu), [], -1.0, 0, 0

    def negatives(u):                                   # uniform, resample pairs seen in training
        j = torch.randint(0, n_items, (len(u),), device=dev)
        while True:
            k = u * n_items + j
            bad_ = key[torch.searchsorted(key, k).clamp(max=len(key) - 1)] == k
            if not bad_.any():
                return j
            j[bad_] = torch.randint(0, n_items, (int(bad_.sum()),), device=dev)

    bar = tqdm(range(1, epochs + 1), desc=f"lr={lr} reg={reg}", mininterval=0.1 if sys.stderr.isatty() else 30)
    for ep in bar:
        order, tot_bpr, tot_reg = torch.randperm(n, device=dev), 0.0, 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            u, i = tu[idx], ti[idx]
            j = negatives(u)
            x = model.score(u, i) - model.score(u, j)
            l2 = (model.user(u) ** 2).sum() + (model.item(i) ** 2).sum() + (model.item(j) ** 2).sum() \
                 + (model.bias(i) ** 2).sum() + (model.bias(j) ** 2).sum()
            bpr, pen = -torch.nn.functional.logsigmoid(x).mean(), reg * l2 / len(idx)
            loss = bpr + pen
            opt.zero_grad(); loss.backward(); opt.step()
            tot_bpr += bpr.detach() * len(idx); tot_reg += pen.detach() * len(idx)
        loss_ep, reg_ep, hr = tot_bpr.item() / n, tot_reg.item() / n, np.nan
        with torch.no_grad():                           # collapse check: norms go to 0
            norms = (model.user.weight.norm(dim=1).mean().item(), model.item.weight.norm(dim=1).mean().item(),
                     model.bias.weight.mean().item(), model.bias.weight.std().item())
        if eval_target is not None and ep % EVAL_EVERY == 0:
            hr = hit_rate(*vectors(model), eval_target, eval_seen)
            if hr > best:
                best, best_ep, bad = hr, ep, 0
            else:
                bad += 1
        curve.append((ep, loss_ep, reg_ep, hr, *norms))
        bar.set_postfix(bpr=f"{loss_ep:.4f}", reg=f"{reg_ep:.4f}", hr=f"{hr:.4f}", best=f"{best:.4f}@{best_ep}",
                        patience=PATIENCE - bad)
        if bad >= PATIENCE:
            tqdm.write(f"   early stop at epoch {ep}: best HR@{K} {best:.4f} at epoch {best_ep}")
            break
    bar.close()
    return model, curve, best_ep, best


# ---------- 1. tune lr x reg: train -> valid ----------
seen_train = seen_index(*train)
pop = torch.bincount(train[1], minlength=n_items).float()       # diagnostic only: BPR should beat popularity
pop_hr = hit_rate(torch.ones(n_users, 1, device=dev), pop[:, None], valid, seen_train)
print(f"   popularity valid HR@{K} {pop_hr:.4f} (diagnostic)", flush=True)
rows, curves = [], []
for lr in LRS:
    for reg in REGS:
        _, curve, ep, hr = train_bpr(train, seen_train, lr, reg, MAX_EPOCHS, valid, seen_train)
        rows.append(("tune", lr, reg, ep, hr, np.nan))
        curves += [(lr, reg, *c) for c in curve]
        print(f"   lr {lr} reg {reg}: best valid HR@{K} {hr:.4f} at epoch {ep}", flush=True)
        pd.DataFrame(curves, columns=["lr", "reg", "epoch", "bpr_loss", "reg_loss", "valid_hr", "user_norm",
                                      "item_norm", "bias_mean", "bias_std"]).to_csv(f"{args.out}/curve.csv", index=False)
_, best_lr, best_reg, best_ep, best_hr, _ = max(rows, key=lambda r: r[4])

# training curves: BPR loss and valid HR per epoch, one line per lr x reg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
cv = pd.read_csv(f"{args.out}/curve.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for (lr, reg), g in cv.groupby(["lr", "reg"]):
    best_line = lr == best_lr and reg == best_reg
    kw = dict(lw=2.2 if best_line else 1, alpha=1 if best_line else 0.6, label=f"lr {lr}, reg {reg}" + (" (best)" if best_line else ""))
    axes[0].plot(g.epoch, g.bpr_loss, **kw)
    axes[1].plot(g.epoch, g.valid_hr, **kw)
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("BPR loss (train)")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel(f"valid HR@{K}")
axes[1].axhline(pop_hr, color="#888780", ls="--", lw=1, label="popularity")
axes[1].legend(frameon=False, fontsize=7)
fig.suptitle(args.category, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{args.out}/train_curve.png", dpi=200); plt.close(fig)

# ---------- 2. refit: train+valid -> test ----------
seen_full = seen_index(*full)
model, _, _, _ = train_bpr(full, seen_full, best_lr, best_reg, best_ep)
test_hr = hit_rate(*vectors(model), test, seen_full)
rows.append(("final", best_lr, best_reg, best_ep, best_hr, test_hr))
pd.DataFrame(rows, columns=["stage", "lr", "reg", "epochs", "valid_hr", "test_hr"]).to_csv(f"{args.out}/results.csv",
                                                                                         index=False)
print(f"== final: lr {best_lr}, reg {best_reg}, {best_ep} epochs | valid HR@{K} {best_hr:.4f} | test HR@{K} {test_hr:.4f}", flush=True)

U, V = (x.cpu().numpy().astype(np.float32) for x in vectors(model))
os.makedirs("data/embeddings", exist_ok=True)
np.save(emb + "_U.npy", U); np.save(emb + "_V.npy", V)
os.makedirs(f"{args.out}/checkpoints", exist_ok=True)
torch.save({"state_dict": model.state_dict(), "lr": best_lr, "reg": best_reg, "epochs": best_ep},
           f"{args.out}/checkpoints/bpr.pt")
print("saved", emb, U.shape, V.shape, "|", args.out)
