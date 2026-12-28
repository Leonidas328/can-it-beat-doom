"""Picklable Gymnasium env factory free of PyTorch/SB3 imports.

Keeping this module torch-free lets Windows SubprocVecEnv workers spawn
lightweight processes without loading CUDA/PyTorch DLLs in every worker.
"""

from __future__ import annotations

from typing import Any

from core.config import load_adapter, load_game_config


class GameEnvFactory:
    """Instantiate a game adapter environment inside a worker process."""

    def __init__(self, game_name: str, env_kwargs: dict[str, Any]) -> None:
        self.game_name = game_name
        self.env_kwargs = env_kwargs

    def __call__(self) -> Any:
        cfg = load_game_config(self.game_name)
        adapter = load_adapter(cfg)
        return adapter.make_env(self.env_kwargs, render_mode=None)
