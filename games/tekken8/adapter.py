"""Tekken 8 screen-capture adapter (offline Practice / VS CPU mode).

Reads only screen pixels (via `ScreenGameEnv`) and sends standard keyboard
inputs — no memory reading or game-file modification. Calibrate the HP bar
ROIs in `config.yaml` to match your resolution/HUD layout.
"""

from __future__ import annotations

import time
from typing import Any

import gymnasium as gym
import numpy as np

from core.adapter import GameAdapter
from core.screen_env import ScreenGameEnv


def _estimate_hp_ratio(frame_rgb: np.ndarray, roi: list[float]) -> float:
    """Estimate filled ratio [0.0, 1.0] of a horizontal HP bar using pixel brightness/saturation.

    `roi` is normalized `[x1, y1, x2, y2]` in [0, 1].
    """
    h, w, _ = frame_rgb.shape
    x1 = int(np.clip(roi[0] * w, 0, w - 1))
    y1 = int(np.clip(roi[1] * h, 0, h - 1))
    x2 = int(np.clip(roi[2] * w, x1 + 1, w))
    y2 = int(np.clip(roi[3] * h, y1 + 1, h))
    bar = frame_rgb[y1:y2, x1:x2].astype(np.float32)

    brightness = bar.max(axis=2)
    saturation = bar.max(axis=2) - bar.min(axis=2)
    filled = (brightness > 110.0) & (saturation > 40.0)
    col_filled = filled.mean(axis=0) > 0.35
    return float(col_filled.mean())


class Tekken8Env(ScreenGameEnv):
    """Gymnasium environment wrapping a live Tekken 8 window."""

    def __init__(
        self,
        actions: list[str],
        window_title: str = "TEKKEN 8",
        region: dict[str, int] | None = None,
        obs_size: tuple[int, int] = (84, 84),
        frame_stack: int = 4,
        step_hold_s: float = 0.06,
        reset_key: str = "f5",
        reset_wait_s: float = 0.8,
        p1_hp_roi: list[float] | None = None,
        p2_hp_roi: list[float] | None = None,
        damage_reward_scale: float = 10.0,
        hurt_penalty_scale: float = 10.0,
        round_win_bonus: float = 5.0,
        round_loss_penalty: float = 5.0,
        step_penalty: float = -0.005,
        render_mode: str | None = None,
    ) -> None:
        super().__init__(
            actions=actions,
            region=region,
            window_title=window_title,
            obs_size=obs_size,
            frame_stack=frame_stack,
            step_hold_s=step_hold_s,
            render_mode=render_mode,
        )
        self.reset_key = reset_key
        self.reset_wait_s = reset_wait_s
        self.p1_hp_roi = p1_hp_roi or [0.06, 0.06, 0.43, 0.095]
        self.p2_hp_roi = p2_hp_roi or [0.57, 0.06, 0.94, 0.095]
        self.damage_reward_scale = damage_reward_scale
        self.hurt_penalty_scale = hurt_penalty_scale
        self.round_win_bonus = round_win_bonus
        self.round_loss_penalty = round_loss_penalty
        self.step_penalty = step_penalty

        self._prev_p1_hp = 1.0
        self._prev_p2_hp = 1.0

    def reset_game(self) -> None:
        _, _, pydirectinput = self._ensure_deps()
        if self.reset_key:
            pydirectinput.press(self.reset_key)
        time.sleep(self.reset_wait_s)
        self._prev_p1_hp = 1.0
        self._prev_p2_hp = 1.0

    def compute_reward_and_done(
        self, frame_rgb: np.ndarray, frame_gray: np.ndarray
    ) -> tuple[float, bool, bool, dict[str, Any]]:
        p1_hp = _estimate_hp_ratio(frame_rgb, self.p1_hp_roi)
        p2_hp = _estimate_hp_ratio(frame_rgb, self.p2_hp_roi)

        dmg_dealt = max(0.0, self._prev_p2_hp - p2_hp)
        dmg_taken = max(0.0, self._prev_p1_hp - p1_hp)

        reward = (
            self.damage_reward_scale * dmg_dealt
            - self.hurt_penalty_scale * dmg_taken
            + self.step_penalty
        )

        terminated = False
        if p2_hp <= 0.02 and self._prev_p2_hp > 0.05:
            reward += self.round_win_bonus
            terminated = True
        elif p1_hp <= 0.02 and self._prev_p1_hp > 0.05:
            reward -= self.round_loss_penalty
            terminated = True

        self._prev_p1_hp = p1_hp
        self._prev_p2_hp = p2_hp
        return reward, terminated, False, {"p1_hp": p1_hp, "p2_hp": p2_hp}


class Tekken8Adapter(GameAdapter):
    name = "tekken8"

    def make_env(
        self,
        env_kwargs: dict[str, Any] | None = None,
        render_mode: str | None = None,
    ) -> gym.Env:
        kwargs = dict(env_kwargs or {})
        actions = kwargs.pop(
            "actions",
            ["noop", "a", "d", "w", "s", "u", "i", "j", "k"],
        )
        obs_size = tuple(kwargs.pop("obs_size", [84, 84]))
        return Tekken8Env(
            actions=actions,
            obs_size=(int(obs_size[0]), int(obs_size[1])),
            render_mode=render_mode,
            **kwargs,
        )


ADAPTER = Tekken8Adapter()
