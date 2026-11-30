"""Vision baseline with a frozen, pretrained DINOv2 encoder (`dino-vbc`).

The from-scratch vision policy (learning/vision.py) learns a small CNN per camera. This variant
instead encodes the screen and robot cameras with a FROZEN DINOv2-base that was fine-tuned on
GUI / app screenshots (a strong, modern visual backbone, pretrained off-benchmark), and trains
only a small head on top. It answers "does a pretrained GUI-vision encoder beat a from-scratch
CNN on ComputerXRobot?" -- a cheap, legitimate ablation using an existing local checkpoint.

For speed the encoder sees two cameras (screen + robot), resized to 224, and its [CLS] token
is used (768-d). Training precomputes the frozen features once; only the head is learned.

    python -m learning.vision_dino train --data data/vision_train_*.npz --epochs 25 --out checkpoints/dinovbc.pt
    python -m benchmark run --agent dinovbc:checkpoints/dinovbc.pt --split test --tasks ...   # name "dino-vbc"
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from learning.dataset import Demonstrations, decode_target
from learning.vision import PROPRIO_DIM, VOCAB, InstructionEncoder, encode_instruction, proprio

DINO_BACKBONE = os.environ.get("DINO_BACKBONE",
                               "/scratch/ma25m004/runs/openapps_675198/checkpoints/best_backbone.pt")
DINO_CAMERAS = ("screen_cam", "robot_cam")  # the two most informative; fewer cams = faster
DINO_RES = 224
DINO_DIM = 768


def _build_dino(device) -> nn.Module:
    from transformers import Dinov2Config, Dinov2Model

    sd = torch.load(DINO_BACKBONE, map_location="cpu", weights_only=False)
    hidden = sd["embeddings.cls_token"].shape[-1]
    nlayers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("encoder.layer."))
    patch = sd["embeddings.patch_embeddings.projection.weight"].shape[-1]
    img = int((((sd["embeddings.position_embeddings"].shape[1] - 1) ** 0.5)) * patch)
    cfg = Dinov2Config(hidden_size=hidden, num_hidden_layers=nlayers, num_attention_heads=hidden // 64,
                       patch_size=patch, image_size=img)
    net = Dinov2Model(cfg)
    net.load_state_dict(sd, strict=False)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def dino_features(dino, images_uint8: torch.Tensor, device) -> torch.Tensor:
    """images_uint8: (B, H, W, 3) uint8 -> (B, 768) frozen [CLS] features."""
    x = images_uint8.permute(0, 3, 1, 2).float().to(device) / 255.0
    x = nn.functional.interpolate(x, size=(DINO_RES, DINO_RES), mode="bilinear", align_corners=False)
    x = (x - _IMAGENET_MEAN.to(device)) / _IMAGENET_STD.to(device)
    out = dino(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]  # [CLS]
    return out


class DinoHead(nn.Module):
    def __init__(self, n_cams: int, hidden: int = 512):
        super().__init__()
        self.instruction = InstructionEncoder()
        in_dim = DINO_DIM * n_cams + 128 + PROPRIO_DIM
        self.head = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 4))

    def forward(self, feats: torch.Tensor, instr: torch.Tensor, instr_idx: torch.Tensor, prop: torch.Tensor):
        out = self.head(torch.cat([feats, self.instruction(instr)[instr_idx], prop], dim=1))
        return torch.cat([out[:, :3], torch.sigmoid(out[:, 3:])], dim=1)


def train_dino_vbc(demos: Demonstrations, out_path, epochs=25, batch_size=256, lr=3e-4, seed=0,
                   device="auto", val_fraction=0.05, verbose=True) -> dict:
    missing = [k for k in (*DINO_CAMERAS, "proprio", "instruction") if k not in demos.images]
    if missing:
        raise ValueError(f"demonstrations lack {missing}; collect them with --vision")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    dino = _build_dino(dev)

    # Precompute frozen features once (the expensive part), batched on the GPU.
    if verbose:
        print(f"precomputing DINOv2 features for {len(demos)} samples x {len(DINO_CAMERAS)} cameras", flush=True)
    feats = []
    for cam in DINO_CAMERAS:
        imgs = torch.from_numpy(np.ascontiguousarray(demos.images[cam]))
        parts = [dino_features(dino, imgs[s:s + 256], dev).cpu() for s in range(0, len(imgs), 256)]
        feats.append(torch.cat(parts))
    feats = torch.cat(feats, dim=1)  # (N, 768*n_cams)
    proprios = torch.from_numpy(np.ascontiguousarray(demos.images["proprio"]))
    instr = torch.from_numpy(np.ascontiguousarray(demos.images["instruction"]).astype(np.int64))
    targets = torch.from_numpy(demos.targets)

    episodes = np.unique(demos.episode)
    val_eps = rng.choice(episodes, max(1, int(len(episodes) * val_fraction)), replace=False)
    is_val = np.isin(demos.episode, val_eps)
    train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)

    net = DinoHead(len(DINO_CAMERAS)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(train_idx) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    weights = torch.tensor([1.0, 1.0, 1.0, 4.0], device=dev)

    def batch_loss(idx):
        i = torch.from_numpy(idx)
        uniq, index = torch.unique(instr[i], dim=0, return_inverse=True)
        pred = net(feats[i].to(dev), uniq.to(dev), index.to(dev), proprios[i].to(dev))
        err = nn.functional.smooth_l1_loss(pred, targets[i].to(dev), reduction="none", beta=0.05)
        return (err * weights).mean()

    history = {"train": [], "val": []}
    t0 = time.time()
    for epoch in range(epochs):
        net.train()
        perm, total = rng.permutation(train_idx), 0.0
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            loss = batch_loss(b)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(b)
        history["train"].append(total / len(perm))
        net.eval()
        with torch.no_grad():
            vals = [batch_loss(val_idx[s:s + 512]).item() * len(val_idx[s:s + 512])
                    for s in range(0, len(val_idx), 512)]
        history["val"].append(sum(vals) / max(len(val_idx), 1))
        if verbose:
            print(f"  epoch {epoch:3d}  train {history['train'][-1]:.4f}  val {history['val'][-1]:.4f}  "
                  f"{time.time() - t0:5.0f}s", flush=True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "dino_vbc", "state_dict": net.state_dict(), "cameras": DINO_CAMERAS,
                "backbone": DINO_BACKBONE, "history": history, "num_samples": len(demos),
                "seed": seed, "epochs": epochs, "task_specs": demos.task_specs}, out_path)
    if verbose:
        print(f"saved {out_path}")
    return history


class DinoVisionPolicy:
    name = "dino-vbc"

    def __init__(self, checkpoint, max_step: float, device: str = "auto"):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if ckpt.get("kind") != "dino_vbc":
            raise ValueError(f"{checkpoint} is not a dino_vbc checkpoint")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.dino = _build_dino(self.device)
        self.net = DinoHead(len(ckpt["cameras"])).to(self.device)
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()
        self.max_step = max_step

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        from learning.vision import CAMERAS, downsample

        feats = []
        for cam in DINO_CAMERAS:
            img = downsample(obs[cam], CAMERAS[cam])
            feats.append(dino_features(self.dino, torch.from_numpy(img)[None], self.device))
        f = torch.cat(feats, dim=1)
        instr = torch.from_numpy(encode_instruction(obs["instruction"]).astype(np.int64))[None].to(self.device)
        prop = torch.from_numpy(proprio(obs))[None].to(self.device)
        pred = self.net(f, instr, torch.zeros(1, dtype=torch.long, device=self.device), prop)
        return decode_target(pred[0].cpu().numpy(), self.max_step)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="train a frozen-DINOv2 vision-BC head")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=25)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    import environment  # noqa: F401
    demos = Demonstrations.concatenate([Demonstrations.load(d) for d in args.data])
    print(f"{len(demos)} samples from {len(demos.task_specs)} episodes")
    train_dino_vbc(demos, args.out, epochs=args.epochs, seed=args.seed, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
