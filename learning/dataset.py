"""Demonstrations: feature extraction, collection with the scripted expert, storage.

Low-dimensional policy input (`low_dim_features`, FEATURE_DIM values):
    tool target / tracking error / finger extension      proprioception
    mouse offset, palm-on-mouse, key/button down          device state
    cursor, click target, target - cursor, right-click?   what the screen shows / needs
    needed mouse button relative to the tool              where the mouse is
    keyboard position relative to the tool                where the keyboard is (it moves
                                                          between scenes)
    one-hot of the next character to type                 task state

Labels ("targets") are the expert's intent rather than its clipped step: the offset from
the current tool target to the expert's waypoint (in cm, length clipped to 5 cm) plus the
finger command. The waypoint offset is close to a linear function of the features (key
position minus tool position, cursor error divided by the mouse gain), which an MLP fits far
more precisely than the saturated per-step action. `decode_target` turns a prediction back
into an environment action exactly the way the expert does.

Collection injects perturbations in the spirit of DART: every so often the executed motion
is pushed off course for a few steps (scaled by the expert's per-phase `noise_scale`), while
the recorded label stays the clean expert action. The expert then recovers, so the data
covers the off-nominal states a slightly imperfect learned policy will visit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from environment.browser import SCREEN_H, SCREEN_W
from environment.computer_env import ComputerUseEnv
from environment.keyboard_layout import KEYS
from environment.task_manager import Task
from learning.scripted_policy import ScriptedPolicy, waypoint_action

WORKSPACE_CENTER = np.array([0.51, -0.075, 0.88])
WORKSPACE_SCALE = 0.2
CHAR_INDEX = {k.char: i for i, k in enumerate(KEYS)}
FEATURE_DIM = 3 + 3 + 1 + 2 + 3 + 2 + 1 + 2 + 2 + 1 + 3 + 3 + len(KEYS)
IMAGE_KEYS = ("robot_cam", "screen")
WAYPOINT_SCALE = 0.01  # label units: 1.0 = 1 cm
WAYPOINT_CLIP = 0.05  # m; longer offsets only matter through their direction


def _screen_norm(px) -> np.ndarray:
    return np.asarray(px, float) / [SCREEN_W / 2, SCREEN_H / 2] - 1.0


def low_dim_features(obs: dict) -> np.ndarray:
    f = np.zeros(FEATURE_DIM, dtype=np.float32)
    i = 0

    def put(values):
        nonlocal i
        values = np.atleast_1d(np.asarray(values, dtype=np.float32))
        f[i : i + len(values)] = values
        i += len(values)

    put((obs["tool_target"] - WORKSPACE_CENTER) / WORKSPACE_SCALE)
    put((obs["tool_pos"] - obs["tool_target"]) * 100.0)
    put(obs["finger"])
    put(obs["mouse_pos"] / 0.08)
    put([obs["palm_on_mouse"], obs["key_down"], obs["button_down"]])
    put(_screen_norm(obs["cursor"]))
    target = obs["click_target_px"]
    put(float(target is not None))
    if target is not None:
        put(_screen_norm(target))
        put((np.asarray(target, float) - obs["cursor"]) / 50.0)
    else:
        i += 4
    put(float(obs["click_button"] == "right"))
    put((obs["mouse_button"] - obs["tool_pos"]) * 10.0)
    put((obs["keyboard_pos"] - obs["tool_pos"]) * 10.0)
    if obs["expected_char"] is not None and obs["expected_char"] in CHAR_INDEX:
        f[i + CHAR_INDEX[obs["expected_char"]]] = 1.0  # non-typeable chars leave the one-hot empty
    i += len(KEYS)
    assert i == FEATURE_DIM
    return f


def encode_target(waypoint_offset: np.ndarray, finger: float) -> np.ndarray:
    offset = np.asarray(waypoint_offset, float)
    dist = np.linalg.norm(offset)
    if dist > WAYPOINT_CLIP:
        offset = offset * (WAYPOINT_CLIP / dist)
    return np.array([*(offset / WAYPOINT_SCALE), finger], dtype=np.float32)


def decode_target(target: np.ndarray, max_step: float) -> np.ndarray:
    """Model output [offset (cm), finger] -> environment action."""
    return waypoint_action(np.asarray(target[:3], float) * WAYPOINT_SCALE, float(target[3]), max_step)


def normalize_action(action: np.ndarray, max_step: float) -> np.ndarray:
    """Environment action -> [dx, dy, dz] / max_step and the finger command."""
    return np.array([*(np.asarray(action[:3]) / max_step), action[3]], dtype=np.float32)


def history_dim(history: int) -> int:
    return FEATURE_DIM * (history + 1) + 4 * history


def stack_history(features: np.ndarray, actions: np.ndarray, episode: np.ndarray, history: int) -> np.ndarray:
    """Inputs for a history-conditioned policy: the current features, the previous `history`
    feature vectors and the previous `history` commanded actions (zeros before an episode
    starts). This is what lets a policy infer hidden dynamics such as control latency or the
    cursor gain from the response to its own recent actions."""
    n = len(features)
    parts = [features]
    for k in range(1, history + 1):
        prev_f = np.zeros_like(features)
        prev_f[k:] = features[:-k]
        prev_f[np.r_[np.zeros(min(k, n), bool), episode[k:] != episode[:-k]]] = 0.0
        parts.append(prev_f)
    for k in range(1, history + 1):
        prev_a = np.zeros_like(actions)
        prev_a[k:] = actions[:-k]
        prev_a[np.r_[np.zeros(min(k, n), bool), episode[k:] != episode[:-k]]] = 0.0
        parts.append(prev_a)
    return np.concatenate(parts, axis=1).astype(np.float32)


class HistoryBuffer:
    """Online counterpart of stack_history for running a policy step by step."""

    def __init__(self, history: int):
        self.history = history
        self.reset()

    def reset(self) -> None:
        self.features = [np.zeros(FEATURE_DIM, np.float32)] * self.history
        self.actions = [np.zeros(4, np.float32)] * self.history

    def inputs(self, features: np.ndarray) -> np.ndarray:
        return np.concatenate([features, *self.features, *self.actions]).astype(np.float32)

    def push(self, features: np.ndarray, action: np.ndarray) -> None:
        if self.history:
            self.features = [features, *self.features[:-1]]
            self.actions = [np.asarray(action, np.float32), *self.actions[:-1]]


@dataclass
class Demonstrations:
    features: np.ndarray  # (N, FEATURE_DIM) float32
    targets: np.ndarray  # (N, 4) float32: waypoint offset (cm), finger command
    episode: np.ndarray  # (N,) int32
    images: dict[str, np.ndarray]  # name -> (N, H, W, 3) uint8 (may be empty)
    task_specs: list[dict]  # one per episode
    actions: np.ndarray | None = None  # (N, 4) commanded actions, normalised (for history inputs)
    dynamics: np.ndarray | None = None  # (n_episodes, DYNAMICS_DIM) privileged hidden-dynamics labels

    def __len__(self) -> int:
        return len(self.targets)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            features=self.features,
            targets=self.targets,
            episode=self.episode,
            task_specs=np.array([json.dumps(s) for s in self.task_specs]),
            **({"actions": self.actions} if self.actions is not None else {}),
            **({"dynamics": self.dynamics} if self.dynamics is not None else {}),
            **{f"image_{k}": v for k, v in self.images.items()},
        )

    @classmethod
    def load(cls, path: str | Path) -> "Demonstrations":
        z = np.load(path)
        images = {k[len("image_"):]: z[k] for k in z.files if k.startswith("image_")}
        specs = [json.loads(s) for s in z["task_specs"]]
        actions = z["actions"] if "actions" in z.files else None
        dynamics = z["dynamics"] if "dynamics" in z.files else None
        return cls(z["features"], z["targets"], z["episode"], images, specs, actions, dynamics)

    @classmethod
    def concatenate(cls, parts: list["Demonstrations"]) -> "Demonstrations":
        offset, episodes = 0, []
        for p in parts:
            episodes.append(p.episode + offset)
            offset += len(p.task_specs)
        keys = set.intersection(*(set(p.images) for p in parts)) if parts else set()
        return cls(
            np.concatenate([p.features for p in parts]),
            np.concatenate([p.targets for p in parts]),
            np.concatenate(episodes),
            {k: np.concatenate([p.images[k] for p in parts]) for k in keys},
            [s for p in parts for s in p.task_specs],
            np.concatenate([p.actions for p in parts]) if all(p.actions is not None for p in parts) else None,
            np.concatenate([p.dynamics for p in parts]) if all(p.dynamics is not None for p in parts) else None,
        )


def collect_demonstrations(
    env: ComputerUseEnv,
    tasks: list[Task],
    noise: float = 0.5,
    perturb_prob: float = 0.03,
    seed: int = 0,
    with_images: bool = False,
    keep_failures: bool = False,
    verbose: bool = True,
    variations: list | None = None,
    dynamics: list | None = None,
    student=None,
    observe=None,
    record_every: int = 1,
) -> Demonstrations:
    """Roll out the scripted expert on `tasks` and record (features, expert target) pairs.

    noise         perturbation size as a fraction of the max step per control step
    perturb_prob  per-step probability of starting a 3-9 step perturbation
    variations    optional SceneVariation per task (environment/variation.py)
    dynamics      optional HiddenDynamics per task (realistic physics; environment/dynamics.py)
    student       optional policy with reset() and act(obs) (DAgger): its actions are executed
                  instead of the expert's, and the expert only labels the states the student
                  visits. Pass keep_failures=True to keep the episodes it fails, which carry
                  most of the corrections.
    observe       optional obs -> {name: array} recorded per step instead of the 64x64
                  images (e.g. learning/vision.py's vision-track inputs); dtypes are kept
    record_every  record one step in this many (the rollout and its perturbations are
                  unchanged; consecutive frames are nearly identical)
    """
    from environment.dynamics import NOMINAL_DYNAMICS, dynamics_vector

    rng = np.random.default_rng(seed)
    expert = ScriptedPolicy(env)
    max_step = env.config.max_step
    feats, targets, actions, eps, specs, dyn_labels = [], [], [], [], [], []
    raw_images = IMAGE_KEYS if with_images and observe is None else ()  # recorded straight from obs
    images: dict[str, list] = {k: [] for k in raw_images}
    for i, task in enumerate(tasks):
        obs = env.reset(task, variation=variations[i] if variations else None,
                        dynamics=dynamics[i] if dynamics else None)
        expert.reset()
        if student is not None:
            student.reset()
        ep_feats, ep_targets, ep_actions, ep_imgs = [], [], [], {k: [] for k in raw_images}
        done = False
        push, push_steps = np.zeros(3), 0
        step = 0
        while not done:
            action = expert.act(obs)
            record = step % record_every == 0
            step += 1
            if record:
                ep_feats.append(low_dim_features(obs))
                ep_targets.append(encode_target(expert.waypoint - env.planned_tool_target(), expert.finger))
                if observe is not None:
                    for k, v in observe(obs).items():
                        ep_imgs.setdefault(k, []).append(v)
                for k in raw_images:
                    ep_imgs[k].append(obs[k])
            if push_steps == 0 and rng.random() < perturb_prob:
                direction = rng.normal(size=3)
                push, push_steps = direction / np.linalg.norm(direction) * noise * max_step, int(rng.integers(3, 10))
            if student is not None:
                executed = np.asarray(student.act(obs), float)
            else:
                executed = action.copy()
            if push_steps and student is None:
                executed[:3] += push * expert.noise_scale
                push_steps -= 1
            if record:
                ep_actions.append(normalize_action(executed, max_step))
            obs, _, done, _ = env.step(executed)
        ok = env.status.success
        if verbose:
            print(f"  {task.name:12s} {getattr(task, 'text', '')!r:32s} "
                  f"{'ok ' if ok else 'FAIL'} {len(ep_targets):4d} steps")
        if ok or keep_failures:
            feats += ep_feats
            targets += ep_targets
            actions += ep_actions
            eps += [len(specs)] * len(ep_targets)
            specs.append(task.spec())
            dyn_labels.append(dynamics_vector(dynamics[i]) if dynamics else dynamics_vector(env.dynamics))
            for k, v in ep_imgs.items():
                images.setdefault(k, []).extend(v)
    return Demonstrations(
        np.asarray(feats, np.float32).reshape(-1, FEATURE_DIM),
        np.asarray(targets, np.float32).reshape(-1, 4),
        np.asarray(eps, np.int32),
        {k: np.asarray(v, np.uint8) if observe is None else np.stack(v) for k, v in images.items() if v},
        specs,
        np.asarray(actions, np.float32).reshape(-1, 4),
        np.asarray(dyn_labels, np.float32).reshape(-1, len(dynamics_vector(NOMINAL_DYNAMICS))),
    )
