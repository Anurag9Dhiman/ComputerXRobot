"""Learned online adaptation (`rma`): a recurrent policy with a privileged dynamics head.

The hard tier hides the dynamics; `bc-gru` (learning/recurrent.py) carries a recurrent state
and can integrate evidence over the episode, but nothing forces that state to represent the
dynamics, so it does not extrapolate past the training range. This policy adds, in the spirit
of Rapid Motor Adaptation (RMA), an auxiliary head that regresses the true hidden-dynamics
summary (environment/dynamics.dynamics_vector, a privileged label available only at training
time) from the same recurrent state the policy acts on. Grounding the state in the actual
dynamics is what lets a *learned* agent identify them online, as the scripted adaptive expert
(learning/adaptive.py) does explicitly -- the one thing bc-gru cannot claim.

    step t input   low-dim features of obs_t and the action executed at t-1 (as bc-gru)
    network        MLP encoder -> GRU -> {policy head on [encoding, state], dynamics head on state}
    loss           behaviour-cloning (smooth L1, finger 4x) + aux * MSE(dyn_hat, dyn_label)
    run time       the dynamics head is dropped; the policy runs step by step like bc-gru,
                   but its state has been trained to encode the dynamics it is adapting to

    python -m learning.rma --data data/rma_hard_train.npz --epochs 50 --seed 0 --out checkpoints/rma_s0.pt
    python -m benchmark run --agent rma:checkpoints/rma_s0.pt --all-hard   # agent name "rma"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from environment.dynamics import DYNAMICS_DIM
from learning.dataset import Demonstrations, decode_target, low_dim_features, normalize_action
from learning.recurrent import CHUNK, _batches, _pad, episode_inputs


class RMANetwork(nn.Module):
    def __init__(self, feature_dim: int, hidden: int = 256, dyn_dim: int = DYNAMICS_DIM):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(feature_dim + 4, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 4))
        # The dynamics head reads the recurrent state alone: it must summarise the episode,
        # not the current frame, so the state is forced to carry the hidden parameters.
        self.dyn_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dyn_dim))

    def forward(self, x, state=None):
        e = self.encoder(x)
        h, state = self.gru(e, state)
        y = self.head(torch.cat([e, h], dim=-1))
        action = torch.cat([y[..., :3], torch.sigmoid(y[..., 3:])], dim=-1)
        return action, self.dyn_head(h), state


def train_rma(demos: Demonstrations, out_path, epochs=50, batch_episodes=8, lr=1e-3, hidden=256,
              seed=0, device="auto", val_fraction=0.1, loss_beta=0.05, aux=0.5, verbose=True) -> dict:
    from learning.policy import pick_device

    if demos.dynamics is None:
        raise ValueError("rma needs demonstrations with hidden-dynamics labels; collect with the "
                         "updated collector (learning/dataset.py stores demos.dynamics)")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = pick_device(device)
    episodes = episode_inputs(demos)  # per-episode (x, y); x is (T, FEATURE_DIM + 4)
    dyn = torch.from_numpy(np.asarray(demos.dynamics, np.float32))  # (n_episodes, DYNAMICS_DIM)
    assert len(dyn) == len(episodes), f"{len(dyn)} dyn labels vs {len(episodes)} episodes"
    n_val = max(1, int(len(episodes) * val_fraction)) if len(episodes) > 1 else 0
    is_val = np.zeros(len(episodes), bool)
    is_val[rng.choice(len(episodes), n_val, replace=False)] = True
    train_eps, val_eps = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    lengths = np.array([len(e[0]) for e in episodes])

    net = RMANetwork(episodes[0][0].shape[1] - 4, hidden).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    weights = torch.tensor([1.0, 1.0, 1.0, 4.0], device=dev)

    def losses(pred_a, pred_d, y, dyn_t, mask):
        err = nn.functional.smooth_l1_loss(pred_a, y, reduction="none", beta=loss_beta) * weights
        bc = (err.mean(-1) * mask).sum()
        # dyn_t: (B, D) broadcast over time; penalise per valid step
        d_err = ((pred_d - dyn_t[:, None, :]) ** 2).mean(-1) * mask
        return bc, d_err.sum(), mask.sum()

    @torch.no_grad()
    def validate() -> float:
        net.eval()
        tot = cnt = 0.0
        for b in _batches(lengths[val_eps], batch_episodes, np.random.default_rng(0)):
            idx = val_eps[b]
            x, y, mask = (t.to(dev) for t in _pad(episodes, idx))
            pa, pd, _ = net(x)
            bc, _, n = losses(pa, pd, y, dyn[idx].to(dev), mask)
            tot, cnt = tot + bc.item(), cnt + n.item()
        return tot / max(cnt, 1.0)

    history = {"train": [], "val": [], "dyn": []}
    for epoch in range(epochs):
        net.train()
        tot = cnt = dtot = 0.0
        for b in _batches(lengths[train_eps], batch_episodes, rng):
            idx = train_eps[b]
            x, y, mask = (t.to(dev) for t in _pad(episodes, idx))
            dyn_t = dyn[idx].to(dev)
            state = None
            for s in range(0, x.shape[1], CHUNK):
                pa, pd, state = net(x[:, s:s + CHUNK], state)
                bc, dloss, n = losses(pa, pd, y[:, s:s + CHUNK], dyn_t, mask[:, s:s + CHUNK])
                loss = (bc + aux * dloss) / n.clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                state = state.detach()
                tot, dtot, cnt = tot + bc.item(), dtot + dloss.item(), cnt + n.item()
        sched.step()
        history["train"].append(tot / max(cnt, 1.0))
        history["dyn"].append(dtot / max(cnt, 1.0))
        history["val"].append(validate() if len(val_eps) else float("nan"))
        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(f"  epoch {epoch:3d}  bc {history['train'][-1]:.5f}  dyn {history['dyn'][-1]:.5f}  "
                  f"val {history['val'][-1]:.5f}", flush=True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "rma", "state_dict": net.state_dict(), "feature_dim": episodes[0][0].shape[1] - 4,
                "hidden": hidden, "aux": aux, "epochs": epochs, "history": history,
                "num_samples": len(demos), "task_specs": demos.task_specs}, out_path)
    if verbose:
        print(f"saved {out_path} ({len(train_eps)} train / {len(val_eps)} val episodes)")
    return history


class RMAPolicy:
    """Runs an RMANetwork step by step, carrying its state; the dynamics head is unused at run
    time (its online estimate is available as `last_dynamics` for analysis)."""

    name = "rma"

    def __init__(self, checkpoint, max_step: float, device: str = "cpu"):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        if ckpt.get("kind") != "rma":
            raise ValueError(f"{checkpoint} is not an rma checkpoint")
        self.device = torch.device(device)
        self.net = RMANetwork(ckpt["feature_dim"], ckpt["hidden"]).to(self.device)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.max_step = max_step
        self.skill = "learned"
        self.reset()

    def reset(self) -> None:
        self.state = None
        self.prev_action = np.zeros(4, np.float32)
        self.last_dynamics = None

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        x = np.concatenate([low_dim_features(obs), self.prev_action]).astype(np.float32)
        a, d, self.state = self.net(torch.from_numpy(x).view(1, 1, -1).to(self.device), self.state)
        self.last_dynamics = d[0, 0].cpu().numpy()
        action = decode_target(a[0, 0].cpu().numpy(), self.max_step)
        self.prev_action = normalize_action(action, self.max_step)
        return action


def _main() -> int:
    p = argparse.ArgumentParser(description="train the learned online-adaptation policy (rma)")
    p.add_argument("--data", required=True, nargs="+", help="demo .npz file(s) with dynamics labels")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--aux", type=float, default=0.5, help="weight on the dynamics-regression loss")
    p.add_argument("--hidden", type=int, default=256)
    args = p.parse_args()
    import environment  # noqa: F401  (GL / pygame env vars)

    parts = [Demonstrations.load(d) for d in args.data]
    demos = parts[0] if len(parts) == 1 else Demonstrations.concatenate(parts)
    train_rma(demos, args.out, epochs=args.epochs, seed=args.seed, aux=args.aux, hidden=args.hidden)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
