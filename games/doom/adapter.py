"""Full-mission Doom adapter using ViZDoom's native DoomGame API.

Runs a complete campaign level from the start (default: bundled `freedoom1.wad`
`E1M1`, or `freedoom2.wad` `MAP01` / custom WAD) with COMPLETE simultaneous
player controls (`MultiBinary`: move, strafe, turn, fire, use doors, run) and
MarI/O-style stall/death auto-reset + exploration/combat reward shaping.
"""

from __future__ import annotations

import os
from collections import deque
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
        frame_stack: int = 4,
        episode_timeout: int = 126000,
        stall_steps: int = 150,
        cell_size: float = 64.0,
        enable_semantic: bool = False,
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
        self.enable_semantic = bool(enable_semantic)
        self.render_mode = render_mode
        self.action_labels = [lbl for _, lbl in DEFAULT_CONTROLS]

        game = vzd.DoomGame()
        wad_path = wad if os.path.isabs(wad) else os.path.join(os.path.dirname(vzd.__file__), wad)
        game.set_doom_game_path(wad_path)
        game.set_doom_map(map_name)
        game.set_doom_skill(self.skill)
        is_render = render_mode in ("human", "rgb_array")
        self._is_gray = not is_render and not self.enable_semantic
        game.set_screen_resolution(
            vzd.ScreenResolution.RES_320X240
            if is_render
            else vzd.ScreenResolution.RES_160X120
        )
        game.set_screen_format(
            vzd.ScreenFormat.GRAY8 if self._is_gray else vzd.ScreenFormat.RGB24
        )
        if self.enable_semantic:
            game.set_depth_buffer_enabled(True)
            game.set_labels_buffer_enabled(True)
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
            low=0,
            high=255,
            shape=(self.frame_stack, self.obs_h, self.obs_w),
            dtype=np.uint8,
        )

        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_rgb: np.ndarray | None = None
        self._last_semantic_grid: np.ndarray | None = None
        self._visited: set[tuple[int, int]] = set()
        self._prev_kills = 0.0
        self._prev_dmg = 0.0
        self._prev_hp = 100.0
        self._prev_items = 0.0
        self._prev_secrets = 0.0
        self._steps_since_progress = 0

    _ENEMY_KEYWORDS = (
        "zombie", "shotgun", "chaingun", "imp", "demon", "spectre",
        "cacodemon", "baron", "knight", "revenant", "mancubus", "arachno",
        "vile", "soul", "elemental", "cyber", "mastermind", "sergeant",
        "trooper", "soldier", "flesh", "trilobite", "snake", "worm", "dead",
    )
    _PICKUP_KEYWORDS = (
        "medikit", "stimpack", "health", "armor", "ammo", "clip", "shell",
        "rocket", "cell", "key", "card", "skull", "shotgun", "chaingun",
        "plasma", "bfg", "chainsaw", "backpack", "bonus", "potion", "helmet",
        "flask", "shield", "pack",
    )

    def _build_semantic_grid(self, state: Any, cols: int = 12, rows: int = 9) -> np.ndarray:
        """MarI/O-style Doom-Sight grid:
          - 0.0..1.0 : corridor depth (0 = wall right ahead, 1 = deep open path)
          - -1.0     : enemy / monster visible in cell
          - +1.5     : pickup / medkit / ammo / key / weapon visible in cell
        """
        depth = getattr(state, "depth_buffer", None)
        if depth is not None:
            d_img = Image.fromarray(np.asarray(depth, dtype=np.uint8), mode="L").resize(
                (cols, rows), resample=Image.BILINEAR
            )
            grid = np.asarray(d_img, dtype=np.float32) / 255.0
        else:
            grid = np.zeros((rows, cols), dtype=np.float32)

        labels_buf = getattr(state, "labels_buffer", None)
        labels = getattr(state, "labels", None)
        if labels_buf is not None and labels:
            h, w = labels_buf.shape[:2]
            enemy_ids: set[int] = set()
            pickup_ids: set[int] = set()
            for lbl in labels:
                name = str(lbl.object_name).lower()
                if "player" in name or "doomguy" in name or "corpse" in name or "blood" in name or "puff" in name:
                    continue
                # Distinguish weapon/ammo pickups vs living monsters carefully
                if any(k in name for k in self._PICKUP_KEYWORDS) and "guy" not in name and "zombie" not in name:
                    pickup_ids.add(int(lbl.value))
                elif any(k in name for k in self._ENEMY_KEYWORDS):
                    enemy_ids.add(int(lbl.value))

            if enemy_ids or pickup_ids:
                cell_h = h / rows
                cell_w = w / cols
                for r in range(rows):
                    y1, y2 = int(r * cell_h), max(int((r + 1) * cell_h), int(r * cell_h) + 1)
                    for c in range(cols):
                        x1, x2 = int(c * cell_w), max(int((c + 1) * cell_w), int(c * cell_w) + 1)
                        patch = labels_buf[y1:y2, x1:x2]
                        if enemy_ids and any(eid in patch for eid in enemy_ids):
                            grid[r, c] = -1.0
                        elif pickup_ids and any(pid in patch for pid in pickup_ids):
                            grid[r, c] = 1.5
        return grid

    def _stack_frame(self, gray_2d: np.ndarray, clear: bool = False) -> np.ndarray:
        if clear or len(self._frames) == 0:
            self._frames.clear()
            for _ in range(self.frame_stack):
                self._frames.append(gray_2d)
        else:
            self._frames.append(gray_2d)
        return np.stack(self._frames, axis=0)

    def _read_obs(self, clear_stack: bool = False) -> np.ndarray:
        state = self.game.get_state()
        if state is None or state.screen_buffer is None:
            if self._last_rgb is None:
                self._last_rgb = np.zeros((240, 320, 3), dtype=np.uint8)
            if self._last_semantic_grid is None:
                self._last_semantic_grid = np.zeros((9, 12), dtype=np.float32)
            blank = np.zeros((self.obs_h, self.obs_w), dtype=np.uint8)
            return self._stack_frame(blank, clear=clear_stack)
        buf = state.screen_buffer
        if self._is_gray or buf.ndim == 2:
            gray_arr = buf if buf.ndim == 2 else buf[:, :, 0]
            self._last_rgb = None
            gray = Image.fromarray(gray_arr, mode="L").resize(
                (self.obs_w, self.obs_h), resample=Image.BILINEAR
            )
            return self._stack_frame(np.asarray(gray, dtype=np.uint8), clear=clear_stack)
        rgb = buf  # (H, W, 3) with RGB24
        self._last_rgb = rgb
        if self.enable_semantic:
            self._last_semantic_grid = self._build_semantic_grid(state, cols=12, rows=9)
        gray = Image.fromarray(rgb, mode="RGB").convert("L").resize(
            (self.obs_w, self.obs_h), resample=Image.BILINEAR
        )
        return self._stack_frame(np.asarray(gray, dtype=np.uint8), clear=clear_stack)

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
        return self._read_obs(clear_stack=True), {"map": self.map_name}

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        btn_vec = [int(bool(v)) for v in np.asarray(action).ravel()[: len(DEFAULT_CONTROLS)]]
        if len(btn_vec) < len(DEFAULT_CONTROLS):
            btn_vec.extend([0] * (len(DEFAULT_CONTROLS) - len(btn_vec)))
        # Opposing-axis mutual exclusion: holding both opposite keys cancels movement.
        # Pairs: (FWD=0, BACK=1), (STR_L=2, STR_R=3), (TRN_L=4, TRN_R=5)
        for a, b in ((0, 1), (2, 3), (4, 5)):
            if btn_vec[a] and btn_vec[b]:
                btn_vec[a] = 0
                btn_vec[b] = 0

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
                reward += 0.4  # exploration reward (rebalanced to favor combat/clearing)
                made_progress = True

            dealt_dmg = dmg > self._prev_dmg
            if kills > self._prev_kills:
                reward += 35.0 * (kills - self._prev_kills)
                made_progress = True
            if dealt_dmg:
                reward += 0.8 * (dmg - self._prev_dmg)
                made_progress = True
            elif btn_vec[6]:  # FIRE pressed with zero damage -> slight discipline penalty
                reward -= 0.02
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

    def preprocess_obs_for_neat(self, obs: Any, env: gym.Env | None = None) -> list[float]:
        # Prefer MarI/O Doom-Sight semantic grid (depth + enemies + pickups) when available.
        if env is not None:
            grid = getattr(env.unwrapped, "_last_semantic_grid", None)
            if grid is not None:
                return np.asarray(grid, dtype=np.float32).ravel().tolist()
        # Fallback: downsample (1, H, W) frame to compact 12x9 grayscale grid.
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
