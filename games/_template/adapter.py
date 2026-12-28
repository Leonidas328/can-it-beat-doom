"""Template adapter for a new game plugin.

Replace `make_env` with your Gymnasium env, emulator wrapper, or a subclass of
`core.screen_env.ScreenGameEnv` for any PC/browser game.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from core.adapter import GameAdapter


class GameTemplateAdapter(GameAdapter):
    name = "__GAME_NAME__"

    def make_env(
        self,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        raise NotImplementedError(
            "Implement make_env() for '__GAME_NAME__' (return a gymnasium.Env "
            "or a subclass of core.screen_env.ScreenGameEnv)."
        )


ADAPTER = GameTemplateAdapter()
