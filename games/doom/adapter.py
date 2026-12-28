"""Full-mission Doom adapter using ViZDoom's native DoomGame API.

Runs a complete campaign level from the start (default: bundled `freedoom1.wad`
`E1M1`, or `freedoom2.wad` `MAP01` / custom WAD) with COMPLETE simultaneous
player controls (`MultiBinary`: move, strafe, turn, fire, use doors, run) and
MarI/O-style stall/death auto-reset + exploration/combat reward shaping.
"""

from __future__ import annotations

import os
from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image

from core.adapter import GameAdapter

# (button_enum_name, short_display_label)
DEFAULT_CONTROLS: list[tuple[str, str]] = [
    ("MOVE_FORWARD", "FWD"),
    ("MOVE_BACKWARD", "BACK"),
    ("MOVE_LEFT", "STR_L"),
    ("MOVE_RIGHT", "STR_R"),
    ("TURN_LEFT", "TRN_L"),
    ("TURN_RIGHT", "TRN_R"),
    ("ATTACK", "FIRE"),
    ("USE", "USE"),
    ("SPEED", "RUN"),
]


class DoomMissionEnv(gym.Env):
    """Full Doom mission with simultaneous multi-button controls & auto-reset."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 35}

    def __init__(
        self,
        wad: str = "freedoom1.wad",
        map_name: str = "E1M1",
        skill: int = 3,
        frame_skip: int = 4,
        obs_size: tuple[int, int] = (84, 84),
        episode_timeout: int = 126000,
        stall_steps: int = 150,
        cell_size: float = 64.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        import vizdoom as vzd

        self._vzd = vzd
        self.wad = wad
        self.map_name = map_name
        self.skill = int(skill)
        self.frame_skip = int(frame_skip)
        self.obs_h, self.obs_w = obs_size
        self.stall_steps = int(stall_steps)
        self.cell_size = float(cell_size)
        self.render_mode = render_mode
        self.action_labels = [lbl for _, lbl in DEFAULT_CONTROLS]

        game = vzd.DoomGame()
        wad_path = wad if os.path.isabs(wad) else os.path.join(os.path.dirname(vzd.__file__), wad)
        game.set_doom_game_path(wad_path)
        game.set_doom_map(map_name)
        game.set_doom_skill(self.skill)
        game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        game.set_screen_format(vzd.ScreenFormat.RGB24)
        game.set_render_hud(True)
        game.set_render_crosshair(True)
        game.set_render_weapon(True)
        game.set_window_visible(False)
        game.set_mode(vzd.Mode.PLAYER)
        game.set_episode_start_time(1)
        game.set_episode_timeout(int(episode_timeout))
        game.set_living_reward(0.0)
        game.set_death_penalty(0.0)
        game.set_map_exit_reward(100.0)

        for btn_name, _ in DEFAULT_CONTROLS:
            game.add_available_button(getattr(vzd.Button, btn_name))

        game.add_available_game_variable(vzd.GameVariable.POSITION_X)
        game.add_available_game_variable(vzd.GameVariable.POSITION_Y)
        game.add_available_game_variable(vzd.GameVariable.KILLCOUNT)
        game.add_available_game_variable(vzd.GameVariable.DAMAGECOUNT)
        game.add_available_game_variable(vzd.GameVariable.HEALTH)
        game.add_available_game_variable(vzd.GameVariable.ARMOR)
        game.add_available_game_variable(vzd.GameVariable.ITEMCOUNT)
        game.add_available_game_variable(vzd.GameVariable.SECRETCOUNT)
        game.init()
        self.game = game

        self.action_space = gym.spaces.MultiBinary(len(DEFAULT_CONTROLS))
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(1, self.obs_h, self.obs_w), dtype=np.uint8
        )

        self._last_rgb: np.ndarray | None = None
        self._visited: set[tuple[int, int]] = set()
        self._prev_kills = 0.0
        self._prev_dmg = 0.0
        self._prev_hp = 100.0
        self._prev_items = 0.0
        self._prev_secrets = 0.0
        self._steps_since_progress = 0

    def _read_obs(self) -> np.ndarray:
        state = self.game.get_state()
        if state is None or state.screen_buffer is None:
            if self._last_rgb is None:
                self._last_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
            return np.zeros((1, self.obs_h, self.obs_w), dtype=np.uint8)
        rgb = state.screen_buffer  # (H, W, 3) with RGB24
        self._last_rgb = rgb
        gray = Image.fromarray(rgb, mode="RGB").convert("L").resize(
            (self.obs_w, self.obs_h), resample=Image.BILINEAR
        )
        return np.asarray(gray, dtype=np.uint8)[np.newaxis, :, :]

    def _read_vars(self) -> tuple[float, float, float, float, float, float, float, float]:
        gv = self._vzd.GameVariable
        return (
            float(self.game.get_game_variable(gv.POSITION_X)),
            float(self.game.get_game_variable(gv.POSITION_Y)),
            float(self.game.get_game_variable(gv.KILLCOUNT)),
            float(self.game.get_game_variable(gv.DAMAGECOUNT)),
            float(self.game.get_game_variable(gv.HEALTH)),
            float(self.game.get_game_variable(gv.ARMOR)),
            float(self.game.get_game_variable(gv.ITEMCOUNT)),
            float(self.game.get_game_variable(gv.SECRETCOUNT)),
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.game.set_seed(int(seed))
        self.game.new_episode()
        x, y, kills, dmg, hp, _armor, items, secrets = self._read_vars()
        self._visited = {(int(x // self.cell_size), int(y // self.cell_size))}
        self._prev_kills = kills
        self._prev_dmg = dmg
        self._prev_hp = hp
        self._prev_items = items
        self._prev_secrets = secrets
        self._steps_since_progress = 0
        return self._read_obs(), {"map": self.map_name}

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        btn_vec = [int(bool(v)) for v in np.asarray(action).ravel()[: len(DEFAULT_CONTROLS)]]
        if len(btn_vec) < len(DEFAULT_CONTROLS):
            btn_vec.extend([0] * (len(DEFAULT_CONTROLS) - len(btn_vec)))

        engine_reward = float(self.game.make_action(btn_vec, self.frame_skip))
        finished = self.game.is_episode_finished()
        dead = self.game.is_player_dead()

        reward = engine_reward - 0.01  # slight time pressure
        made_progress = False
        info: dict[str, Any] = {"dead": dead, "map": self.map_name}

        if not finished:
            x, y, kills, dmg, hp, armor, items, secrets = self._read_vars()
            cell = (int(x // self.cell_size), int(y // self.cell_size))
            if cell not in self._visited:
                self._visited.add(cell)
                reward += 0.6  # exploration reward (like MarI/O moving right)
                made_progress = True

            if kills > self._prev_kills:
                reward += 10.0 * (kills - self._prev_kills)
                made_progress = True
            if dmg > self._prev_dmg:
                reward += 0.25 * (dmg - self._prev_dmg)
                made_progress = True
            if items > self._prev_items:
                reward += 2.0 * (items - self._prev_items)
                made_progress = True
            if secrets > self._prev_secrets:
                reward += 5.0 * (secrets - self._prev_secrets)
                made_progress = True
            if hp < self._prev_hp:
                reward -= 0.1 * (self._prev_hp - hp)

            self._prev_kills = kills
            self._prev_dmg = dmg
            self._prev_hp = hp
            self._prev_items = items
            self._prev_secrets = secrets
            info.update(
                {"kills": kills, "hp": hp, "armor": armor, "cells": len(self._visited)}
            )

        if dead:
            reward -= 10.0

        if made_progress:
            self._steps_since_progress = 0
        else:
            self._steps_since_progress += 1

        terminated = bool(finished)
        truncated = bool(not finished and self._steps_since_progress >= self.stall_steps)
        return self._read_obs(), float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self._last_rgb

    def close(self) -> None:
        if hasattr(self, "game") and self.game is not None:
            self.game.close()


class DoomAdapter(GameAdapter):
    name = "doom"

    def make_env(
        self,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        kwargs = dict(env_kwargs or {})
        obs_size = tuple(kwargs.pop("obs_size", [84, 84]))
        return DoomMissionEnv(
            obs_size=(int(obs_size[0]), int(obs_size[1])),
            render_mode=render_mode,
            **kwargs,
        )

    def preprocess_obs_for_neat(self, obs: Any) -> list[float]:
        # Downsample (1, H, W) frame to compact 12x9 grayscale grid for NEAT.
        frame = obs[0] if np.asarray(obs).ndim == 3 else obs
        img = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="L").resize(
            (12, 9), resample=Image.BILINEAR
        )
        return (np.asarray(img, dtype=np.float32) / 255.0).ravel().tolist()

    def action_from_neat(self, outputs: list[float], action_space: gym.Space) -> Any:
        """Convert NEAT outputs to MultiBinary(9) with opposing-axis mutual exclusion.

        Prevents genomes from freezing in place by holding FWD+BACK, STR_L+STR_R,
        or TRN_L+TRN_R simultaneously (the stronger output wins each pair).
        """
        out = [float(v) for v in outputs]
        btn = [1 if v > 0.0 else 0 for v in out]
        # Opposing pairs: (FWD=0, BACK=1), (STR_L=2, STR_R=3), (TRN_L=4, TRN_R=5)
        for a, b in ((0, 1), (2, 3), (4, 5)):
            if btn[a] and btn[b]:
                if out[a] >= out[b]:
                    btn[b] = 0
                else:
                    btn[a] = 0
        return np.asarray(btn, dtype=np.int8)


ADAPTER = DoomAdapter()
