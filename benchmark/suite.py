"""The fixed, versioned episode suite.

A split pairs a *content* split (which strings, queries, files the tasks use; see
environment/task_manager.SPLITS) with a *scene* distribution (environment/variation.py):

    train          training content    id scenes        for collecting demonstrations / RL
    val            training content    id scenes        model selection (separate seeds from train)
    test           held-out content    id scenes        main test: unseen strings, familiar scenes
    test_layout    held-out content    ood_layout       devices moved beyond the training range
    test_visual    held-out content    ood_visual       unseen lighting, colours, wallpaper, camera offset
    test_dynamics  held-out content    ood_dynamics     unseen cursor gain, key stiffness, mouse friction

Hard tier: realistic physics with hidden dynamics (environment/dynamics.py), which the agent
never observes and has to infer from how the world responds:

    hard_train     training content    id scenes, real_id dynamics
    hard_val       training content    id scenes, real_id dynamics (own seeds)
    hard_test      held-out content    id scenes, real_id dynamics
    hard_test_ood  held-out content    id scenes, real_ood dynamics (beyond every training range)

Every episode is fully determined by its EpisodeSpec (task, text, scene distribution, seed),
and the specs of a split are a pure function of the benchmark version: seeds come from a
stable hash of (split, task, index), so two machines evaluate exactly the same episodes.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass

import numpy as np

from environment.task_manager import SPLITS as CONTENT_SPLITS
from environment.task_manager import TASKS, Task, make_task
from environment.dynamics import HiddenDynamics, sample_dynamics
from environment.keyboard_layout import KEYS
from environment.variation import SceneVariation, sample_variation


@dataclass(frozen=True)
class SplitSpec:
    content: str  # "train" | "test"
    scene: str  # variation distribution
    description: str
    dynamics: str = "none"  # hidden-dynamics distribution (environment/dynamics.py)

    @property
    def physics(self) -> str:
        return "nominal" if self.dynamics == "none" else "realistic"


SPLITS: dict[str, SplitSpec] = {
    "train": SplitSpec("train", "id", "training content, in-distribution scenes"),
    "val": SplitSpec("train", "id", "training content, in-distribution scenes, own seeds: for model selection"),
    "test": SplitSpec("test", "id", "held-out content, in-distribution scenes"),
    "test_layout": SplitSpec("test", "ood_layout", "held-out content, keyboard and mouse moved beyond the training range"),
    "test_visual": SplitSpec("test", "ood_visual", "held-out content, unseen lighting / colours / wallpaper / camera offset"),
    "test_dynamics": SplitSpec("test", "ood_dynamics", "held-out content, unseen cursor gain / key stiffness / mouse friction"),
    "hard_train": SplitSpec("train", "id", "realistic physics, hidden dynamics (training range)", "real_id"),
    "hard_val": SplitSpec("train", "id", "realistic physics, hidden dynamics (training range), own seeds", "real_id"),
    "hard_test": SplitSpec("test", "id", "realistic physics, held-out content, hidden dynamics (training range)",
                           "real_id"),
    "hard_test_ood": SplitSpec("test", "id", "realistic physics, held-out content, hidden dynamics beyond every "
                                             "training range", "real_ood"),
}
TEST_SPLITS = ("test", "test_layout", "test_visual", "test_dynamics")
HARD_TEST_SPLITS = ("hard_test", "hard_test_ood")
TASK_ORDER = tuple(TASKS)  # sorted by level in task_manager
EPISODES_PER_TASK = 20  # per task and test split -> 180 episodes per split


def _seed(*parts: str | int) -> int:
    """Stable 32-bit seed (Python's hash() is salted per process)."""
    return zlib.crc32("/".join(map(str, parts)).encode())


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str  # "<split>/<task>/<index>"
    split: str
    task: str
    level: int
    text: str
    scene: str
    seed: int
    dynamics: str = "none"

    def make_task(self) -> Task:
        return make_task(self.task, self.text)

    def variation(self) -> SceneVariation:
        return sample_variation(self.scene, np.random.default_rng(self.seed))

    def hidden_dynamics(self) -> HiddenDynamics:
        return sample_dynamics(self.dynamics, np.random.default_rng(_seed(self.seed, "dynamics")), len(KEYS))

    @property
    def physics(self) -> str:
        return "nominal" if self.dynamics == "none" else "realistic"

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.dynamics == "none":  # v1.0 episode records are unchanged
            d.pop("dynamics")
        return d


# ----------------------------------------------------------------- curated task suite
# The benchmark's canonical, enumerated task list: 50 named instances spanning all 13 skills
# and 4 levels, each on held-out (test) content -- the way ROSWorld enumerates its 40 tasks.
# The procedural splits (episodes() below) remain the broad evaluation; this is the headline
# suite, evaluated per instance over several seeds and under each split's scene / dynamics.
CURATED_SUITE: tuple[tuple[str, str], ...] = (
    # L1 (12)
    ("type_key", "a"), ("type_key", "g"), ("type_key", "q"), ("type_key", "z"), ("type_key", "4"),
    ("open_app", "browser"), ("open_app", "editor"), ("open_app", "files"),
    ("close_window", "files"),
    ("switch_app", "files=>browser"), ("switch_app", "editor=>browser"), ("switch_app", "browser=>editor"),
    # L2 (18)
    ("type_text", "arm"), ("type_text", "mouse"), ("type_text", "render"), ("type_text", "buffer 5"),
    ("type_text", "quartz"), ("type_text", "night owl"), ("type_text", "vector"),
    ("clear_text", "shopping list"), ("clear_text", "quick note 42"), ("clear_text", "stale draft"),
    ("clear_text", "clear this"),
    ("open_file", "papers.txt"), ("open_file", "readme.txt"),
    ("append_text", "email tom"), ("append_text", "sign form"), ("append_text", "order parts"),
    ("append_text", "log hours"),
    ("close_via_menu", "files"),
    # L3 (14)
    ("search", "mouse control"), ("search", "vision transformer"), ("search", "quantum computing"),
    ("search", "home workout"), ("search", "stock market"), ("search", "machine vision"),
    ("search", "climate data"),
    ("open_result", "robotics research papers"), ("open_result", "mouse control"),
    ("edit_text", "test build 2=>test build 5"), ("edit_text", "stand up 9=>stand up 8"),
    ("edit_text", "level one=>level two"), ("edit_text", "hello bob=>hello sam"),
    ("edit_text", "demo at 4=>demo at 6"),
    # L4 (6)
    ("write_note", "send report"), ("write_note", "lab at 9"), ("write_note", "fix bug 12"),
    ("write_note", "renew license"), ("write_note", "order cables"), ("write_note", "clean the lab"),
)
SUITE_SEEDS = 5  # episodes per curated task per split (for a confidence interval)


def curated_episodes(split: str, seeds: int = SUITE_SEEDS) -> list[EpisodeSpec]:
    """The 50-task curated suite as episodes under `split`'s scene / dynamics (seeds per task)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {list(SPLITS)}")
    spec = SPLITS[split]
    out = []
    for idx, (task, text) in enumerate(CURATED_SUITE):
        for s in range(seeds):
            out.append(EpisodeSpec(
                episode_id=f"{split}/suite/{idx:03d}/{s:02d}",
                split=split, task=task, level=TASKS[task].level, text=text,
                scene=spec.scene, seed=_seed(split, "suite", idx, s), dynamics=spec.dynamics,
            ))
    return out


def episodes(split: str, tasks: tuple[str, ...] | list[str] | None = None,
             per_task: int = EPISODES_PER_TASK) -> list[EpisodeSpec]:
    """The episode list of a split, in a fixed order."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; choose from {list(SPLITS)}")
    spec = SPLITS[split]
    out = []
    for task in tasks or TASK_ORDER:
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}")
        texts = CONTENT_SPLITS[task][spec.content]
        order = np.random.default_rng(_seed(split, task, "order")).permutation(len(texts))
        for i in range(per_task):
            out.append(EpisodeSpec(
                episode_id=f"{split}/{task}/{i:03d}",
                split=split,
                task=task,
                level=TASKS[task].level,
                text=texts[order[i % len(texts)]],
                scene=spec.scene,
                seed=_seed(split, task, i),
                dynamics=spec.dynamics,
            ))
    return out
