"""ViZDoom adapter (supports VizdoomBasic-v1, VizdoomDeadlyCorridor-v1, etc.).

Uses ViZDoom's official Gymnasium wrapper with a lightweight screen-only
observation wrapper (resized with Pillow) so SB3 `CnnPolicy` works directly
without needing extra dependencies.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image

from core.adapter import GameAdapter


class _ScreenOnlyWrapper(gym.ObservationWrapper):
    """Extract 'screen' from ViZDoom Dict obs, resize, and convert to (1, H, W) grayscale."""

    def __init__(self, env: gym.Env, obs_size: tuple[int, int] = (84, 84)) -> None:
        super().__init__(env)
        self.obs_h, self.obs_w = obs_size
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(1, self.obs_h, self.obs_w), dtype=np.uint8
        )

    def observation(self, obs: dict[str, Any]) -> np.ndarray:
        frame = obs["screen"]
        img = Image.fromarray(frame)
        if frame.ndim == 3 and frame.shape[2] == 3:
            img = img.convert("L")
        elif frame.ndim == 3 and frame.shape[2] == 1:
            img = Image.fromarray(frame[:, :, 0], mode="L")
        img = img.resize((self.obs_w, self.obs_h), resample=Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
        return arr[np.newaxis, :, :]


class DoomAdapter(GameAdapter):
    name = "doom"

    def make_env(
        self,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        from vizdoom import gymnasium_wrapper  # noqa: F401 - registers Vizdoom envs

        kwargs = dict(env_kwargs or {})
        scenario = kwargs.pop("scenario", "VizdoomBasic-v1")
        obs_size = tuple(kwargs.pop("obs_size", [84, 84]))
        frame_skip = int(kwargs.pop("frame_skip", 4))

        env = gym.make(
            scenario,
            frame_skip=frame_skip,
            render_mode=render_mode,
            **kwargs,
        )
        return _ScreenOnlyWrapper(env, obs_size=(int(obs_size[0]), int(obs_size[1])))

    def preprocess_obs_for_neat(self, obs: Any) -> list[float]:
        # Downsample (1, H, W) frame to compact 12x9 grayscale grid for NEAT.
        frame = obs[0] if np.asarray(obs).ndim == 3 else obs
        img = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="L").resize(
            (12, 9), resample=Image.BILINEAR
        )
        return (np.asarray(img, dtype=np.float32) / 255.0).ravel().tolist()


ADAPTER = DoomAdapter()
