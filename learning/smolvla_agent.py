"""Run a fine-tuned SmolVLA policy as a ComputerXRobot agent (vision track).

Imports lerobot, so it runs only in the lerobot env (which also runs the sim). The policy is
loaded from a fine-tuned checkpoint; each step we build the observation batch it expects
(state + two camera images + the task string) and map its predicted action back to an env
action [dx, dy, dz, finger].
"""

from __future__ import annotations

import numpy as np

from learning.smolvla_convert import IMG_HW, VLA_CAMERAS, _resize, vla_state
from learning.vision import CAMERAS, downsample, proprio


class SmolVLAPolicyRunner:
    name = "smolvla"

    def __init__(self, checkpoint: str, max_step: float, device: str = "auto"):
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint)
        self.policy.to(self.device).eval()
        # The saved pre/post-processors tokenize the task and normalise / unnormalise.
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=checkpoint)
        self.max_step = max_step
        self.reset()

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def _image(self, obs, cam):
        img = _resize(downsample(obs[cam], CAMERAS[cam]), IMG_HW)  # HWC uint8
        return self.torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255.0  # (1,3,H,W) [0,1]

    def act(self, obs: dict) -> np.ndarray:
        with self.torch.no_grad():
            batch = {
                "observation.state": self.torch.from_numpy(vla_state(proprio(obs))).float()[None],
                "task": obs["instruction"],
            }
            for key, cam in VLA_CAMERAS:
                batch[f"observation.images.{key}"] = self._image(obs, cam)
            batch = self.pre(batch)                      # tokenise task + normalise + to device
            action = self.policy.select_action(batch)
            action = self.post(action)                   # unnormalise
        a = np.asarray(action.squeeze(0).float().cpu().numpy())
        # Our 4-D action was padded to SmolVLA's 6; [dx,dy,dz] are in units of max_step.
        return np.array([*(a[:3] * self.max_step), float(np.clip(a[3], 0.0, 1.0))])
