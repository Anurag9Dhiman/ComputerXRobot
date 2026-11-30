"""Convert ComputerXRobot vision demonstrations to a LeRobotDataset for SmolVLA fine-tuning.

Runs in the lerobot env (py3.12). Reads one or more vision .npz demo files (collected with
`benchmark collect --vision`) and writes a LeRobotDataset with:

    observation.state            proprioception (learning/vision.proprio)
    observation.images.screen    screen camera (the desktop)
    observation.images.robot     robot camera (the workspace)
    action                       the executed env action [dx, dy, dz, finger], normalised
    task                         the instruction string

    <lerobot-python> -m learning.smolvla_convert --data data/vision_train_*.npz --repo-id cxr/vla --root data/lerobot_cxr
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from learning.dataset import Demonstrations

# SmolVLA's pretrained I/O spec (lerobot/smolvla_base): 3 cameras at 256x256, state-dim 6,
# action-dim 6. We conform to it so fine-tuning reuses the pretrained architecture directly.
# camera1 = the screen (what to do), camera2 = the workspace, camera3 = the keyboard.
VLA_CAMERAS = (("camera1", "screen_cam"), ("camera2", "robot_cam"), ("camera3", "keyboard_cam"))
STATE_DIM = 6   # first 6 proprio dims (tool target + tracking error)
ACTION_DIM = 6  # [dx, dy, dz, finger, 0, 0] -- our 4-D action padded to SmolVLA's 6
IMG_HW = (256, 256)


def vla_state(prop: np.ndarray) -> np.ndarray:
    return np.asarray(prop[:STATE_DIM], np.float32)


def pad_action(action4: np.ndarray) -> np.ndarray:
    a = np.zeros(ACTION_DIM, np.float32)
    a[:4] = np.asarray(action4, np.float32)[:4]
    return a


def _resize(img: np.ndarray, hw=IMG_HW) -> np.ndarray:
    """Nearest-neighbour resize of an HWC uint8 image (no extra deps)."""
    h, w = hw
    ys = (np.linspace(0, img.shape[0] - 1, h)).astype(int)
    xs = (np.linspace(0, img.shape[1] - 1, w)).astype(int)
    return img[ys][:, xs]


def build(data_paths, repo_id: str, root: str, fps: int = 25):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    demos = Demonstrations.concatenate([Demonstrations.load(p) for p in data_paths])
    for k in (*[cam for _, cam in VLA_CAMERAS], "proprio", "instruction"):
        if k not in demos.images:
            raise ValueError(f"demos lack {k!r}; collect with --vision")
    features = {
        "observation.state": {"dtype": "float32", "shape": (STATE_DIM,), "names": None},
        "action": {"dtype": "float32", "shape": (ACTION_DIM,), "names": None},
    }
    for key, _ in VLA_CAMERAS:
        features[f"observation.images.{key}"] = {
            "dtype": "video", "shape": (*IMG_HW, 3), "names": ["height", "width", "channel"]}
    root = Path(root)
    if root.exists():
        import shutil
        shutil.rmtree(root)
    ds = LeRobotDataset.create(repo_id=repo_id, fps=fps, features=features, root=root, use_videos=True,
                               image_writer_threads=4)

    specs = demos.task_specs
    actions = demos.actions if demos.actions is not None else demos.targets
    instr_by_ep = {}
    # instruction stored as encoded ids per frame; recover the raw text from the task spec instead.
    from environment.task_manager import make_task
    order = np.argsort(demos.episode, kind="stable")
    ep_ids = demos.episode[order]
    boundaries = np.flatnonzero(np.diff(ep_ids)) + 1
    groups = np.split(order, boundaries)
    for ep_idx, idx in enumerate(groups):
        spec = specs[ep_idx]
        task = make_task(spec["task"], spec.get("text"))
        instruction = task.instruction
        for j in idx:
            frame = {
                "observation.state": vla_state(demos.images["proprio"][j]),
                "action": pad_action(actions[j]),
                "task": instruction,
            }
            for key, cam in VLA_CAMERAS:
                frame[f"observation.images.{key}"] = _resize(demos.images[cam][j])
            ds.add_frame(frame)
        ds.save_episode()
    print(f"wrote LeRobotDataset: {ds.num_episodes} episodes, {ds.num_frames} frames -> {root}")
    return ds


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--repo-id", default="cxr/vla")
    p.add_argument("--root", required=True)
    p.add_argument("--fps", type=int, default=25)
    args = p.parse_args(argv)
    import environment  # noqa: F401
    build(args.data, args.repo_id, args.root, args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
