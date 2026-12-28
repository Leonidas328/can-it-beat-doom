"""CartPole-v1 smoke-test adapter (verifies PPO, DQN, and NEAT pipelines)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from core.adapter import GameAdapter


class CartPoleAdapter(GameAdapter):
    name = "cartpole"

    def make_env(
        self,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        return gym.make("CartPole-v1", render_mode=render_mode, **(env_kwargs or {}))


ADAPTER = CartPoleAdapter()
