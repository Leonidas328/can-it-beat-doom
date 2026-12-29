"""Doom v2 adapter: Dict(image, state) + Discrete(14) macro actions for RecurrentPPO.

Fixes the v1 ceiling:
  - Clean Discrete(14) macro controls (no 512 conflicting binary combos)
  - Structured HUD/motion state vector so the LSTM knows HP, ammo, angle, velocity & stuckness
  - Native GRAY8 84x84 + frame_stack for fast rendering (RGB24 320x240 for --watch)
  - Combat + ammo-discipline + progress reward shaping
"""

from __future__ import annotations

import math
import os
from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image

from core.adapter import GameAdapter

# Button order registered inside ViZDoom:
#   0=MOVE_FORWARD, 1=MOVE_BACKWARD, 2=MOVE_LEFT, 3=MOVE_RIGHT,
#   4=TURN_LEFT, 5=TURN_RIGHT, 6=ATTACK, 7=USE, 8=SPEED
DOOM_BUTTONS: list[str] = [
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "ATTACK",
    "USE",
    "SPEED",
]

# Clean, mutually-exclusive macro actions: (label, 9-element button vector)
MACRO_ACTIONS: list[tuple[str, list[int]]] = [
    ("FWD",       [1, 0, 0, 0, 0, 0, 0, 0, 0]),
    ("RUN",       [1, 0, 0, 0, 0, 0, 0, 0, 1]),
    ("TRN_L",     [0, 0, 0, 0, 1, 0, 0, 0, 0]),
    ("TRN_R",     [0, 0, 0, 0, 0, 1, 0, 0, 0]),
    ("FWD+L",     [1, 0, 0, 0, 1, 0, 0, 0, 1]),
    ("FWD+R",     [1, 0, 0, 0, 0, 1, 0, 0, 1]),
    ("STR_L",     [0, 0, 1, 0, 0, 0, 0, 0, 1]),
    ("STR_R",     [0, 0, 0, 1, 0, 0, 0, 0, 1]),
    ("FIRE",      [0, 0, 0, 0, 0, 0, 1, 0, 0]),
    ("FWD+F",     [1, 0, 0, 0, 0, 0, 1, 0, 0]),
    ("L+FIRE",    [0, 0, 0, 0, 1, 0, 1, 0, 0]),
    ("R+FIRE",    [0, 0, 0, 0, 0, 1, 1, 0, 0]),
    ("BACK",      [0, 1, 0, 0, 0, 0, 0, 0, 0]),
    ("USE",       [1, 0, 0, 0, 0, 0, 0, 1, 0]),
]


class DoomV2Env(gym.Env):
    """RecurrentPPO-ready Doom campaign environment with Dict(image, state) obs."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 35}

    def __init__(
        self,
        wad: str = "freedoom1.wad",
        map_name: str = "E1M1",
        skill: int = 3,
        frame_skip: int = 4,
        obs_size: tuple[int, int] = (84, 84),
        frame_stack: int = 2,
        episode_timeout: int = 126000,
        stall_steps: int = 100,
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
        self.frame_stack = max(1, int(frame_stack))
        self.stall_steps = int(stall_steps)
        self.cell_size = float(cell_size)
        self.render_mode = render_mode
        self.action_labels = [lbl for lbl, _ in MACRO_ACTIONS]

        is_render = render_mode in ("human", "rgb_array")
        self._is_gray = not is_render

        game = vzd.DoomGame()
        wad_path = wad if os.path.isabs(wad) else os.path.join(os.path.dirname(vzd.__file__), wad)
        game.set_doom_game_path(wad_path)
        game.set_doom_map(map_name)
        game.set_doom_skill(self.skill)
        game.set_screen_resolution(
            vzd.ScreenResolution.RES_320X240 if is_render else vzd.ScreenResolution.RES_160X120
        )
        game.set_screen_format(vzd.ScreenFormat.GRAY8 if self._is_gray else vzd.ScreenFormat.RGB24)
        game.set_render_hud(True)
        game.set_render_crosshair(True)
        game.set_render_weapon(True)
        game.set_window_visible(False)
        game.set_mode(vzd.Mode.PLAYER)
        game.set_episode_start_time(1)
        game.set_episode_timeout(int(episode_timeout))
        game.set_living_reward(0.0)
        game.set_death_penalty(0.0)
        game.set_map_exit_reward(150.0)

        for btn_name in DOOM_BUTTONS:
            game.add_available_button(getattr(vzd.Button, btn_name))

        for var_name in (
            "POSITION_X",
            "POSITION_Y",
            "ANGLE",
            "VELOCITY_X",
            "VELOCITY_Y",
            "KILLCOUNT",
            "DAMAGECOUNT",
            "HEALTH",
            "ARMOR",
            "AMMO2",
            "ITEMCOUNT",
            "SECRETCOUNT",
        ):
            game.add_available_game_variable(getattr(vzd.GameVariable, var_name))
        game.init()
        self.game = game

        self.action_space = gym.spaces.Discrete(len(MACRO_ACTIONS))
        # Compact state vector: [hp, armor, ammo, sin(ang), cos(ang), vx, vy, speed, stall_frac, last_fire]
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.frame_stack, self.obs_h, self.obs_w),
                    dtype=np.uint8,
                ),
                "state": gym.spaces.Box(
                    low=-10.0, high=10.0, shape=(10,), dtype=np.float32
                ),
            }
        )

        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_rgb: np.ndarray | None = None
        self._visited: set[tuple[int, int]] = set()
        self._prev_kills = 0.0
        self._prev_dmg = 0.0
        self._prev_hp = 100.0
        self._prev_ammo = 50.0
        self._prev_items = 0.0
        self._prev_secrets = 0.0
        self._steps_since_progress = 0
        self._last_fired = 0.0

    def _read_vars(self) -> dict[str, float]:
        gv = self._vzd.GameVariable
        return {
            "x": float(self.game.get_game_variable(gv.POSITION_X)),
            "y": float(self.game.get_game_variable(gv.POSITION_Y)),
            "angle": float(self.game.get_game_variable(gv.ANGLE)),
            "vx": float(self.game.get_game_variable(gv.VELOCITY_X)),
            "vy": float(self.game.get_game_variable(gv.VELOCITY_Y)),
            "kills": float(self.game.get_game_variable(gv.KILLCOUNT)),
            "dmg": float(self.game.get_game_variable(gv.DAMAGECOUNT)),
            "hp": float(self.game.get_game_variable(gv.HEALTH)),
            "armor": float(self.game.get_game_variable(gv.ARMOR)),
            "ammo": float(self.game.get_game_variable(gv.AMMO2)),
            "items": float(self.game.get_game_variable(gv.ITEMCOUNT)),
            "secrets": float(self.game.get_game_variable(gv.SECRETCOUNT)),
        }

    def _build_state_vec(self, v: dict[str, float]) -> np.ndarray:
        rad = math.radians(v["angle"])
        vx_n = float(np.clip(v["vx"] / 20.0, -5.0, 5.0))
        vy_n = float(np.clip(v["vy"] / 20.0, -5.0, 5.0))
        spd_n = float(np.clip(math.hypot(v["vx"], v["vy"]) / 20.0, 0.0, 5.0))
        stall_f = float(np.clip(self._steps_since_progress / max(1, self.stall_steps), 0.0, 1.0))
        return np.asarray(
            [
                np.clip(v["hp"] / 100.0, 0.0, 2.0),
                np.clip(v["armor"] / 100.0, 0.0, 2.0),
                np.clip(v["ammo"] / 50.0, 0.0, 4.0),
                math.sin(rad),
                math.cos(rad),
                vx_n,
                vy_n,
                spd_n,
                stall_f,
                self._last_fired,
            ],
            dtype=np.float32,
        )

    def _read_image(self, clear_stack: bool = False) -> np.ndarray:
        state = self.game.get_state()
        if state is None or state.screen_buffer is None:
            if self._last_rgb is None:
                self._last_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
            frame_2d = np.zeros((self.obs_h, self.obs_w), dtype=np.uint8)
        else:
            buf = state.screen_buffer
            if self._is_gray or buf.ndim == 2:
                gray_arr = buf if buf.ndim == 2 else buf[:, :, 0]
                self._last_rgb = None
                gray = Image.fromarray(gray_arr, mode="L").resize(
                    (self.obs_w, self.obs_h), resample=Image.BILINEAR
                )
            else:
                self._last_rgb = buf
                gray = Image.fromarray(buf, mode="RGB").convert("L").resize(
                    (self.obs_w, self.obs_h), resample=Image.BILINEAR
                )
            frame_2d = np.asarray(gray, dtype=np.uint8)

        if clear_stack or len(self._frames) == 0:
            self._frames.clear()
            for _ in range(self.frame_stack):
                self._frames.append(frame_2d)
        else:
            self._frames.append(frame_2d)
        return np.stack(self._frames, axis=0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.game.set_seed(int(seed))
        self.game.new_episode()
        v = self._read_vars()
        self._visited = {(int(v["x"] // self.cell_size), int(v["y"] // self.cell_size))}
        self._prev_kills = v["kills"]
        self._prev_dmg = v["dmg"]
        self._prev_hp = v["hp"]
        self._prev_ammo = v["ammo"]
        self._prev_items = v["items"]
        self._prev_secrets = v["secrets"]
        self._steps_since_progress = 0
        self._last_fired = 0.0
        obs = {
            "image": self._read_image(clear_stack=True),
            "state": self._build_state_vec(v),
        }
        return obs, {"map": self.map_name}

    def step(
        self, action: Any
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        idx = int(np.asarray(action).item())
        idx = max(0, min(len(MACRO_ACTIONS) - 1, idx))
        _lbl, btn_vec = MACRO_ACTIONS[idx]
        self._last_fired = 1.0 if btn_vec[6] else 0.0

        engine_reward = float(self.game.make_action(btn_vec, self.frame_skip))
        finished = self.game.is_episode_finished()
        dead = self.game.is_player_dead()

        reward = engine_reward - 0.01
        made_progress = False
        info: dict[str, Any] = {"dead": dead, "map": self.map_name}

        if not finished:
            v = self._read_vars()
            cell = (int(v["x"] // self.cell_size), int(v["y"] // self.cell_size))
            if cell not in self._visited:
                self._visited.add(cell)
                reward += 0.35
                made_progress = True

            dealt_dmg = v["dmg"] > self._prev_dmg
            if v["kills"] > self._prev_kills:
                reward += 35.0 * (v["kills"] - self._prev_kills)
                made_progress = True
            if dealt_dmg:
                reward += 0.8 * (v["dmg"] - self._prev_dmg)
                made_progress = True
            elif btn_vec[6] and v["ammo"] < self._prev_ammo:
                reward -= 0.05  # discourage wasting ammo on walls

            if v["items"] > self._prev_items:
                reward += 2.0 * (v["items"] - self._prev_items)
                made_progress = True
            if v["secrets"] > self._prev_secrets:
                reward += 5.0 * (v["secrets"] - self._prev_secrets)
                made_progress = True
            if v["hp"] < self._prev_hp:
                reward -= 0.15 * (self._prev_hp - v["hp"])

            self._prev_kills = v["kills"]
            self._prev_dmg = v["dmg"]
            self._prev_hp = v["hp"]
            self._prev_ammo = v["ammo"]
            self._prev_items = v["items"]
            self._prev_secrets = v["secrets"]
            state_vec = self._build_state_vec(v)
            info.update(
                {"kills": v["kills"], "hp": v["hp"], "armor": v["armor"], "cells": len(self._visited)}
            )
        else:
            state_vec = np.zeros((10,), dtype=np.float32)

        if dead:
            reward -= 12.0

        if made_progress:
            self._steps_since_progress = 0
        else:
            self._steps_since_progress += 1

        terminated = bool(finished)
        truncated = bool(not finished and self._steps_since_progress >= self.stall_steps)
        obs = {
            "image": self._read_image(clear_stack=False),
            "state": state_vec,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self._last_rgb

    def close(self) -> None:
        if hasattr(self, "game") and self.game is not None:
            self.game.close()


class DoomV2Adapter(GameAdapter):
    name = "doom_v2"

    def make_env(
        self,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        kwargs = dict(env_kwargs or {})
        obs_size = tuple(kwargs.pop("obs_size", [84, 84]))
        return DoomV2Env(
            obs_size=(int(obs_size[0]), int(obs_size[1])),
            render_mode=render_mode,
            **kwargs,
        )


ADAPTER = DoomV2Adapter()
