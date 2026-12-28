"""Base GameAdapter interface.

Every game plugin in `games/<name>/adapter.py` exposes a class subclassing
`GameAdapter` (or a `make_env(cfg, render_mode=None)` factory returning a
Gymnasium `Env`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import gymnasium as gym


class GameAdapter(ABC):
    """Contract that plugs any game into the shared training/eval pipeline."""

    name: str

    @abstractmethod
    def make_env(
        self,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        """Return a fresh Gymnasium environment instance for this game."""

    def preprocess_obs_for_neat(self, obs: Any) -> list[float]:
        """Flatten an observation into a 1D float vector for NEAT genomes.

        Override this for image/dict observations (e.g., downsample or extract
        compact tile/enemy features like MarI/O).
        """
        import numpy as np

        return np.asarray(obs, dtype=np.float32).ravel().tolist()

    def action_from_neat(self, outputs: list[float], action_space: gym.Space) -> Any:
        """Map NEAT network outputs to a valid Gymnasium action."""
        import numpy as np

        if isinstance(action_space, gym.spaces.Discrete):
            return int(np.argmax(outputs))
        if isinstance(action_space, gym.spaces.Box):
            low, high = action_space.low, action_space.high
            out = np.clip(np.asarray(outputs, dtype=np.float32), -1.0, 1.0)
            return low + (out + 1.0) * 0.5 * (high - low)
        if isinstance(action_space, gym.spaces.MultiBinary):
            return (np.asarray(outputs) > 0.0).astype(np.int8)
        raise NotImplementedError(f"Unsupported NEAT action space: {action_space}")
