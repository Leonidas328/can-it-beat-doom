"""Reusable Gymnasium base environment for screen-capture PC/browser games.

Install optional dependencies with:
    uv pip install -e ".[screen]"   (or: uv add mss opencv-python pydirectinput pygetwindow)
"""

from __future__ import annotations

from abc import abstractmethod
from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np


class ScreenGameEnv(gym.Env):
    """Capture a screen region (or window), stack grayscale frames, send keypresses.

    Subclasses only need to implement:
      - `compute_reward_and_done(frame, info)`
      - `reset_game()`
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 15}

    def __init__(
        self,
        actions: list[str],
        region: dict[str, int] | None = None,
        window_title: str | None = None,
        obs_size: tuple[int, int] = (84, 84),
        frame_stack: int = 4,
        step_hold_s: float = 0.05,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.actions = actions
        self.region = region
        self.window_title = window_title
        self.obs_size = obs_size
        self.frame_stack = frame_stack
        self.step_hold_s = step_hold_s
        self.render_mode = render_mode

        h, w = obs_size
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(frame_stack, h, w), dtype=np.uint8
        )
        self.action_space = gym.spaces.Discrete(len(actions))

        self._frames: deque[np.ndarray] = deque(maxlen=frame_stack)
        self._sct: Any = None
        self._last_rgb: np.ndarray | None = None

    def _ensure_deps(self) -> tuple[Any, Any, Any]:
        try:
            import cv2
            import mss
            import pydirectinput
        except ImportError as exc:
            raise ImportError(
                "Screen capture requires optional packages: mss, opencv-python, pydirectinput. "
                "Install with: uv pip install mss opencv-python pydirectinput pygetwindow"
            ) from exc
        if self._sct is None:
            self._sct = mss.mss()
        return mss, cv2, pydirectinput

    def _resolve_region(self) -> dict[str, int]:
        if self.region is not None:
            return self.region
        if self.window_title:
            import pygetwindow as gw

            wins = gw.getWindowsWithTitle(self.window_title)
            if not wins:
                raise RuntimeError(f"Window not found matching title: {self.window_title!r}")
            win = wins[0]
            return {
                "left": int(win.left),
                "top": int(win.top),
                "width": int(win.width),
                "height": int(win.height),
            }
        self._ensure_deps()
        return self._sct.monitors[1]

    def _grab_frame(self) -> np.ndarray:
        _, cv2, _ = self._ensure_deps()
        raw = np.array(self._sct.grab(self._resolve_region()))
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGB)
        self._last_rgb = rgb
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        w, h = self.obs_size[1], self.obs_size[0]
        return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)

    def _press_action(self, action_idx: int) -> None:
        import time

        _, _, pydirectinput = self._ensure_deps()
        key = self.actions[action_idx]
        if key == "noop" or not key:
            time.sleep(self.step_hold_s)
            return
        pydirectinput.keyDown(key)
        time.sleep(self.step_hold_s)
        pydirectinput.keyUp(key)

    @abstractmethod
    def reset_game(self) -> None:
        """Send whatever keypress/click restarts the game."""

    @abstractmethod
    def compute_reward_and_done(
        self, frame_rgb: np.ndarray, frame_gray: np.ndarray
    ) -> tuple[float, bool, bool, dict[str, Any]]:
        """Return (reward, terminated, truncated, info) from the latest frame."""

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.reset_game()
        frame = self._grab_frame()
        self._frames.clear()
        for _ in range(self.frame_stack):
            self._frames.append(frame)
        return np.stack(self._frames, axis=0), {}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self._press_action(int(action))
        frame = self._grab_frame()
        self._frames.append(frame)
        assert self._last_rgb is not None
        reward, terminated, truncated, info = self.compute_reward_and_done(
            self._last_rgb, frame
        )
        return np.stack(self._frames, axis=0), float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self._last_rgb

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None
