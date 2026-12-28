"""MarI/O-style continuous live visualizer built with pygame-ce.

Displays a single persistent dark-themed window containing:
  - Left: Live gameplay stream (continuous across deaths/retries)
  - Top-right: Live neural network topology (input grid -> hidden -> outputs)
  - Bottom-right: Active inputs/actions, generation/fitness stats, and curve

Press ESC or close the window to stop training cleanly (best genome is saved).
"""

from __future__ import annotations

from typing import Any

import numpy as np


class NeatLiveVisualizer:
    """Single-window MarI/O-style dashboard for NEAT neuroevolution."""

    BG = (14, 16, 22)
    PANEL = (22, 26, 36)
    BORDER = (44, 52, 70)
    TEXT = (228, 234, 245)
    MUTED = (130, 142, 168)
    ACCENT = (86, 180, 255)
    POS = (62, 224, 130)
    NEG = (240, 82, 92)
    WARN = (255, 198, 70)

    def __init__(
        self,
        title: str = "game-ai-lab — NEAT Live",
        width: int = 1280,
        height: int = 720,
        input_grid: tuple[int, int] = (12, 9),
        action_labels: list[str] | None = None,
    ) -> None:
        import pygame

        self.pygame = pygame
        pygame.init()
        pygame.display.set_caption(title)
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont("consolas", 22, bold=True)
        self.font_md = pygame.font.SysFont("consolas", 15, bold=True)
        self.font_sm = pygame.font.SysFont("consolas", 12)
        self.input_grid = input_grid
        self.action_labels = action_labels or []
        self.closed = False

        self.best_history: list[float] = []
        self.avg_history: list[float] = []
        self._node_pos_cache: dict[tuple[Any, ...], dict[int, tuple[int, int]]] = {}

    def record_generation(self, best_fitness: float, avg_fitness: float) -> None:
        self.best_history.append(float(best_fitness))
        self.avg_history.append(float(avg_fitness))

    def _poll_events(self) -> bool:
        pygame = self.pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.closed = True
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.closed = True
                return False
        return True

    def _get_action_labels(self, n_out: int) -> list[str]:
        if len(self.action_labels) == n_out:
            return self.action_labels
        return [f"A{i}" for i in range(n_out)]

    def _layout_nodes(
        self,
        rect: Any,
        input_keys: list[int],
        output_keys: list[int],
        hidden_keys: list[int],
    ) -> dict[int, tuple[int, int]]:
        sig = (tuple(hidden_keys), len(input_keys), len(output_keys), rect.x, rect.y, rect.w, rect.h)
        if sig in self._node_pos_cache:
            return self._node_pos_cache[sig]

        pos: dict[int, tuple[int, int]] = {}
        cols, rows = self.input_grid
        if cols * rows == len(input_keys):
            cell_w = max(8, min(14, (rect.w * 0.28) // cols))
            cell_h = max(8, min(14, (rect.h - 48) // rows))
            start_x = rect.x + 22
            start_y = rect.y + (rect.h - rows * cell_h) // 2 + 10
            for idx, k in enumerate(input_keys):
                r, c = divmod(idx, cols)
                pos[k] = (int(start_x + c * cell_w + cell_w / 2), int(start_y + r * cell_h + cell_h / 2))
        else:
            step = max(4, (rect.h - 48) / max(1, len(input_keys)))
            for idx, k in enumerate(input_keys):
                pos[k] = (rect.x + 36, int(rect.y + 34 + idx * step))

        out_x = rect.right - 92
        out_span = max(40, rect.h - 68)
        for idx, k in enumerate(output_keys):
            frac = (idx + 0.5) / max(1, len(output_keys))
            pos[k] = (out_x, int(rect.y + 42 + frac * out_span))

        if hidden_keys:
            mid_x1 = rect.x + int(rect.w * 0.45)
            mid_x2 = rect.x + int(rect.w * 0.68)
            for idx, k in enumerate(sorted(hidden_keys)):
                col_t = (idx % 3) / 2.0
                row_t = (idx + 0.5) / max(1, len(hidden_keys))
                x = int(mid_x1 + col_t * (mid_x2 - mid_x1))
                y = int(rect.y + 44 + row_t * max(40, rect.h - 72))
                pos[k] = (x, y)

        self._node_pos_cache[sig] = pos
        if len(self._node_pos_cache) > 64:
            self._node_pos_cache.clear()
        return pos

    def _draw_panel(self, rect: Any, title: str | None = None) -> None:
        pygame = self.pygame
        pygame.draw.rect(self.screen, self.PANEL, rect, border_radius=8)
        pygame.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=8)
        if title:
            lbl = self.font_md.render(title, True, self.ACCENT)
            self.screen.blit(lbl, (rect.x + 12, rect.y + 8))

    def _draw_network(
        self,
        rect: Any,
        genome: Any,
        neat_config: Any,
        inputs: list[float],
        outputs: list[float],
        active_action: int | None,
    ) -> None:
        pygame = self.pygame
        self._draw_panel(rect, "LIVE NEURAL TOPOLOGY")

        input_keys = list(neat_config.genome_config.input_keys)
        output_keys = list(neat_config.genome_config.output_keys)
        hidden_keys = [k for k in genome.nodes.keys() if k not in output_keys]
        pos = self._layout_nodes(rect, input_keys, output_keys, hidden_keys)

        input_vals = {k: (inputs[i] if i < len(inputs) else 0.0) for i, k in enumerate(input_keys)}
        output_vals = {k: (outputs[i] if i < len(outputs) else 0.0) for i, k in enumerate(output_keys)}

        # Draw connections first (keep crisp & legible: cap alpha/width by weight * input).
        conns = [c for c in genome.connections.values() if c.enabled]
        # Draw strongest 240 connections when network is dense so stream stays ultra-clean.
        if len(conns) > 240:
            conns = sorted(
                conns,
                key=lambda c: abs(c.weight * (input_vals.get(c.key[0], 0.5))),
                reverse=True,
            )[:240]

        for c in conns:
            src, dst = c.key
            if src not in pos or dst not in pos:
                continue
            strength = c.weight * input_vals.get(src, 0.6)
            mag = min(1.0, abs(strength) / 2.5)
            if mag < 0.08:
                continue
            base = self.POS if c.weight >= 0 else self.NEG
            color = (
                int(self.PANEL[0] + (base[0] - self.PANEL[0]) * (0.28 + 0.72 * mag)),
                int(self.PANEL[1] + (base[1] - self.PANEL[1]) * (0.28 + 0.72 * mag)),
                int(self.PANEL[2] + (base[2] - self.PANEL[2]) * (0.28 + 0.72 * mag)),
            )
            width = 1 if mag < 0.55 else 2
            pygame.draw.line(self.screen, color, pos[src], pos[dst], width)

        # Input vision grid squares (MarI/O Doom-Sight color coding)
        #   < 0.0  -> Enemy (red)
        #   > 1.05 -> Pickup / item / ammo (green)
        #   0..1   -> Corridor depth (dark = near wall, bright blue-white = open)
        for k in input_keys:
            v = float(input_vals.get(k, 0.0))
            if v < -0.1:
                cell_col = (240, 64, 72)
            elif v > 1.05:
                cell_col = (56, 232, 132)
            else:
                d = float(np.clip(v, 0.0, 1.0))
                cell_col = (int(26 + d * 180), int(30 + d * 205), int(42 + d * 213))
            x, y = pos[k]
            pygame.draw.rect(self.screen, cell_col, (x - 4, y - 4, 8, 8))

        # Hidden nodes
        for k in hidden_keys:
            x, y = pos[k]
            pygame.draw.circle(self.screen, self.WARN, (x, y), 6)
            pygame.draw.circle(self.screen, self.BG, (x, y), 6, 1)

        # Output action nodes + labels
        labels = self._get_action_labels(len(output_keys))
        active_set = (
            set(active_action)
            if isinstance(active_action, (list, tuple, set))
            else ({active_action} if active_action is not None else set())
        )
        for i, k in enumerate(output_keys):
            x, y = pos[k]
            is_active = i in active_set
            val = float(output_vals.get(k, 0.0))
            color = self.POS if is_active else (70, 82, 106)
            radius = 9 if is_active else 7
            pygame.draw.circle(self.screen, color, (x, y), radius)
            pygame.draw.circle(self.screen, self.TEXT if is_active else self.BORDER, (x, y), radius, 1)
            txt = f"{labels[i]} {val:+.2f}"
            lbl = self.font_sm.render(txt, True, self.POS if is_active else self.MUTED)
            self.screen.blit(lbl, (x + 14, y - 7))

        meta = self.font_sm.render(
            f"inputs:{len(input_keys)}  hidden:{len(hidden_keys)}  conns:{sum(1 for c in genome.connections.values() if c.enabled)}",
            True,
            self.MUTED,
        )
        self.screen.blit(meta, (rect.x + 12, rect.bottom - 20))

    def _draw_chart(self, rect: Any) -> None:
        pygame = self.pygame
        pygame.draw.rect(self.screen, (16, 19, 27), rect, border_radius=6)
        pygame.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=6)
        lbl = self.font_sm.render("FITNESS CURVE (BEST / AVG)", True, self.MUTED)
        self.screen.blit(lbl, (rect.x + 8, rect.y + 5))

        if len(self.best_history) < 2:
            hint = self.font_sm.render("waiting for generation data...", True, (85, 95, 118))
            self.screen.blit(hint, (rect.x + 8, rect.centery - 6))
            return

        vals = self.best_history + self.avg_history
        lo, hi = min(vals), max(vals)
        span = max(1e-3, hi - lo)
        pad_x, pad_top, pad_bot = 10, 24, 10
        cw = rect.w - pad_x * 2
        ch = rect.h - pad_top - pad_bot

        def to_pts(series: list[float]) -> list[tuple[int, int]]:
            n = len(series)
            return [
                (
                    int(rect.x + pad_x + (i / max(1, n - 1)) * cw),
                    int(rect.y + pad_top + (1.0 - (v - lo) / span) * ch),
                )
                for i, v in enumerate(series)
            ]

        pygame.draw.lines(self.screen, self.ACCENT, False, to_pts(self.avg_history), 2)
        pygame.draw.lines(self.screen, self.POS, False, to_pts(self.best_history), 2)

    def _draw_actions_strip(self, rect: Any, n_actions: int, active_action: Any) -> None:
        pygame = self.pygame
        labels = self._get_action_labels(n_actions)
        active_set = (
            set(active_action)
            if isinstance(active_action, (list, tuple, set))
            else ({active_action} if active_action is not None else set())
        )
        gap = 6
        btn_w = max(40, (rect.w - gap * (len(labels) - 1)) // max(1, len(labels)))
        for i, name in enumerate(labels):
            bx = rect.x + i * (btn_w + gap)
            brect = pygame.Rect(bx, rect.y, btn_w, rect.h)
            on = i in active_set
            pygame.draw.rect(self.screen, (28, 72, 48) if on else (24, 28, 38), brect, border_radius=5)
            pygame.draw.rect(self.screen, self.POS if on else self.BORDER, brect, width=2 if on else 1, border_radius=5)
            lbl = self.font_sm.render(name, True, self.POS if on else self.MUTED)
            self.screen.blit(lbl, (brect.centerx - lbl.get_width() // 2, brect.centery - lbl.get_height() // 2))

    def render_frame(
        self,
        frame_rgb: np.ndarray | None,
        genome: Any,
        neat_config: Any,
        inputs: list[float],
        outputs: list[float],
        active_action: Any,
        stats: dict[str, Any],
        target_fps: int = 35,
    ) -> bool:
        """Draw one frame of the live dashboard. Returns False if user closed the window."""
        if self.closed or not self._poll_events():
            return False

        pygame = self.pygame
        self.screen.fill(self.BG)

        # Header
        title = self.font_lg.render(
            f"DOOM // NEAT LIVE  —  GEN {stats.get('gen', 0)}   GENOME {stats.get('genome_idx', 0)}/{stats.get('pop_size', 0)}",
            True,
            self.TEXT,
        )
        self.screen.blit(title, (18, 12))
        hint = self.font_sm.render("ESC to stop & save best", True, self.MUTED)
        self.screen.blit(hint, (self.width - hint.get_width() - 18, 18))

        # Left gameplay panel
        game_rect = pygame.Rect(18, 48, 720, 560)
        self._draw_panel(game_rect, "LIVE GAME STREAM")
        if frame_rgb is not None and frame_rgb.ndim == 3:
            surf = pygame.surfarray.make_surface(np.transpose(frame_rgb, (1, 0, 2)))
            inner = pygame.Rect(game_rect.x + 10, game_rect.y + 34, game_rect.w - 20, game_rect.h - 46)
            scaled = pygame.transform.smoothscale(surf, (inner.w, inner.h))
            self.screen.blit(scaled, inner.topleft)

        # Active action buttons bar below gameplay
        strip_rect = pygame.Rect(18, 622, 720, 38)
        self._draw_actions_strip(strip_rect, len(outputs), active_action)

        # Status line under actions
        status_txt = (
            f"REWARD: {stats.get('ep_reward', 0.0):+6.2f}   "
            f"BEST EVER: {stats.get('best_ever', 0.0):6.2f}   "
            f"DEATHS/RETRIES: {stats.get('retries', 0)}   "
            f"SPECIES: {stats.get('species', 1)}   "
            f"STEP: {stats.get('step', 0)}   "
            f"FPS: {self.clock.get_fps():4.1f}"
        )
        self.screen.blit(self.font_md.render(status_txt, True, self.WARN), (18, 678))

        # Top-right Neural Topology panel
        net_rect = pygame.Rect(754, 48, self.width - 772, 412)
        self._draw_network(net_rect, genome, neat_config, inputs, outputs, active_action)

        # Bottom-right Telemetry panel + chart
        tele_rect = pygame.Rect(754, 474, self.width - 772, 228)
        self._draw_panel(tele_rect, "EVOLUTION TELEMETRY")
        chart_rect = pygame.Rect(tele_rect.x + 12, tele_rect.y + 36, tele_rect.w - 24, tele_rect.h - 86)
        self._draw_chart(chart_rect)

        foot = self.font_sm.render(
            f"Gen Best: {stats.get('gen_best', 0.0):.2f}   Avg: {stats.get('gen_avg', 0.0):.2f}   "
            f"Scenario: {stats.get('scenario', '')}",
            True,
            self.MUTED,
        )
        self.screen.blit(foot, (tele_rect.x + 12, tele_rect.bottom - 32))

        pygame.display.flip()
        if target_fps > 0:
            self.clock.tick(target_fps)
        return True

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.pygame.quit()


class AgentStreamViewer:
    """Sleek live gameplay + CNN vision + action probability viewer for PPO/DQN."""

    BG = NeatLiveVisualizer.BG
    PANEL = NeatLiveVisualizer.PANEL
    BORDER = NeatLiveVisualizer.BORDER
    TEXT = NeatLiveVisualizer.TEXT
    MUTED = NeatLiveVisualizer.MUTED
    ACCENT = NeatLiveVisualizer.ACCENT
    POS = NeatLiveVisualizer.POS
    NEG = NeatLiveVisualizer.NEG
    WARN = NeatLiveVisualizer.WARN

    def __init__(
        self,
        title: str = "can-it-beat-doom — Live Agent",
        width: int = 1280,
        height: int = 720,
        action_labels: list[str] | None = None,
    ) -> None:
        import pygame

        self.pygame = pygame
        pygame.init()
        pygame.display.set_caption(title)
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont("consolas", 21, bold=True)
        self.font_md = pygame.font.SysFont("consolas", 14, bold=True)
        self.font_sm = pygame.font.SysFont("consolas", 12)
        self.action_labels = action_labels or []
        self.closed = False
        self.reward_history: list[float] = []

    def _draw_panel(self, rect: Any, title: str) -> None:
        pygame = self.pygame
        pygame.draw.rect(self.screen, self.PANEL, rect, border_radius=8)
        pygame.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=8)
        self.screen.blit(self.font_md.render(title, True, self.ACCENT), (rect.x + 12, rect.y + 8))

    def _draw_feature_grid(
        self,
        rect: Any,
        cnn_obs: np.ndarray | None,
        feat_maps: np.ndarray | None,
    ) -> None:
        pygame = self.pygame
        self._draw_panel(rect, "CNN VISION & FEATURE MAPS")

        # 84x84 grayscale input (left side of panel)
        if cnn_obs is not None:
            arr = np.asarray(cnn_obs, dtype=np.uint8)
            if arr.ndim == 3:
                arr = arr[0]
            rgb = np.stack([arr] * 3, axis=-1)
            surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
            size = 132
            self.screen.blit(pygame.transform.scale(surf, (size, size)), (rect.x + 12, rect.y + 34))
            lbl = self.font_sm.render("84x84 INPUT", True, self.MUTED)
            self.screen.blit(lbl, (rect.x + 12, rect.y + 170))

        # Top-12 live CNN activation maps (4x3 grid on right side)
        if feat_maps is not None and feat_maps.ndim == 3:
            n_maps = min(12, feat_maps.shape[0])
            gx0 = rect.x + 158
            gy0 = rect.y + 34
            tile = 40
            gap = 6
            for i in range(n_maps):
                r, c = divmod(i, 4)
                fm = feat_maps[i].astype(np.float32)
                lo, hi = float(fm.min()), float(fm.max())
                norm = (fm - lo) / max(1e-5, hi - lo)
                # Cool cyan-to-white activation tint
                rgb_fm = np.stack(
                    [
                        np.clip(norm * 140, 0, 255),
                        np.clip(norm * 235, 0, 255),
                        np.clip(40 + norm * 215, 0, 255),
                    ],
                    axis=-1,
                ).astype(np.uint8)
                s = pygame.surfarray.make_surface(np.transpose(rgb_fm, (1, 0, 2)))
                tx = gx0 + c * (tile + gap)
                ty = gy0 + r * (tile + gap)
                self.screen.blit(pygame.transform.scale(s, (tile, tile)), (tx, ty))
            lbl2 = self.font_sm.render("CONV LAYER ACTIVATIONS (TOP 12)", True, self.MUTED)
            self.screen.blit(lbl2, (gx0, gy0 + 3 * (tile + gap) + 2))

    def _draw_action_probs(
        self,
        rect: Any,
        action_probs: list[float] | None,
        active_set: set[int],
    ) -> None:
        pygame = self.pygame
        self._draw_panel(rect, "POLICY OUTPUT PROBABILITIES")
        labels = self.action_labels
        n = len(action_probs) if action_probs else len(labels)
        if n == 0:
            return
        row_h = max(18, (rect.h - 42) // n)
        bar_x = rect.x + 70
        bar_w = rect.w - 134
        for i in range(n):
            name = labels[i] if i < len(labels) else f"A{i}"
            p = float(action_probs[i]) if (action_probs and i < len(action_probs)) else (1.0 if i in active_set else 0.0)
            p = float(np.clip(p, 0.0, 1.0))
            on = i in active_set
            y = rect.y + 34 + i * row_h
            self.screen.blit(
                self.font_sm.render(name, True, self.POS if on else self.MUTED),
                (rect.x + 12, y + 2),
            )
            bg_rect = pygame.Rect(bar_x, y + 3, bar_w, max(10, row_h - 8))
            pygame.draw.rect(self.screen, (14, 17, 24), bg_rect, border_radius=3)
            fill_w = int(bar_w * p)
            if fill_w > 0:
                pygame.draw.rect(
                    self.screen,
                    self.POS if on else self.ACCENT,
                    pygame.Rect(bar_x, y + 3, fill_w, max(10, row_h - 8)),
                    border_radius=3,
                )
            pygame.draw.rect(self.screen, self.BORDER, bg_rect, width=1, border_radius=3)
            self.screen.blit(
                self.font_sm.render(f"{p * 100:4.0f}%", True, self.TEXT if on else self.MUTED),
                (bar_x + bar_w + 8, y + 2),
            )

    def _draw_reward_curve(self, rect: Any) -> None:
        pygame = self.pygame
        self._draw_panel(rect, "LIVE REWARD TRACE")
        if len(self.reward_history) < 2:
            return
        vals = self.reward_history[-160:]
        lo, hi = min(vals), max(vals)
        span = max(1e-3, hi - lo)
        pad_x, pad_top, pad_bot = 12, 34, 12
        cw = rect.w - pad_x * 2
        ch = rect.h - pad_top - pad_bot
        pts = [
            (
                int(rect.x + pad_x + (i / max(1, len(vals) - 1)) * cw),
                int(rect.y + pad_top + (1.0 - (v - lo) / span) * ch),
            )
            for i, v in enumerate(vals)
        ]
        pygame.draw.lines(self.screen, self.POS, False, pts, 2)

    def render_frame(
        self,
        frame_rgb: np.ndarray | None,
        active_action: Any,
        stats: dict[str, Any],
        target_fps: int = 9,
        cnn_obs: np.ndarray | None = None,
        feat_maps: np.ndarray | None = None,
        action_probs: list[float] | None = None,
    ) -> bool:
        pygame = self.pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self.closed = True
                return False

        self.reward_history.append(float(stats.get("ep_reward", 0.0)))
        if len(self.reward_history) > 400:
            self.reward_history = self.reward_history[-400:]

        self.screen.fill(self.BG)
        header = self.font_lg.render(
            f"{stats.get('title', 'PPO AGENT')}  —  EP {stats.get('ep', 1)}/{stats.get('episodes', 1)}  "
            f"STEP {stats.get('step', 0)}   (1.0x @ {target_fps} FPS)",
            True,
            self.TEXT,
        )
        self.screen.blit(header, (16, 12))
        hint = self.font_sm.render("ESC to close", True, self.MUTED)
        self.screen.blit(hint, (self.width - hint.get_width() - 16, 18))

        # Left gameplay panel
        game_rect = pygame.Rect(16, 46, 720, 562)
        self._draw_panel(game_rect, "LIVE GAME STREAM")
        if frame_rgb is not None and frame_rgb.ndim == 3:
            surf = pygame.surfarray.make_surface(np.transpose(frame_rgb, (1, 0, 2)))
            inner = pygame.Rect(game_rect.x + 10, game_rect.y + 34, game_rect.w - 20, game_rect.h - 44)
            self.screen.blit(pygame.transform.smoothscale(surf, (inner.w, inner.h)), inner.topleft)

        # Action strip under gameplay
        labels = self.action_labels
        active_set = (
            set(active_action)
            if isinstance(active_action, (list, tuple, set))
            else ({active_action} if active_action is not None else set())
        )
        if labels:
            strip_y = 622
            gap = 6
            btn_w = max(44, (720 - gap * (len(labels) - 1)) // len(labels))
            for i, name in enumerate(labels):
                bx = 16 + i * (btn_w + gap)
                brect = pygame.Rect(bx, strip_y, btn_w, 38)
                on = i in active_set
                pygame.draw.rect(self.screen, (28, 72, 48) if on else (24, 28, 38), brect, border_radius=5)
                pygame.draw.rect(self.screen, self.POS if on else self.BORDER, brect, width=2 if on else 1, border_radius=5)
                lbl = self.font_sm.render(name, True, self.POS if on else self.MUTED)
                self.screen.blit(lbl, (brect.centerx - lbl.get_width() // 2, brect.centery - lbl.get_height() // 2))

        status = (
            f"REWARD: {stats.get('ep_reward', 0.0):+6.2f}   "
            f"KILLS: {int(stats.get('kills', 0))}   "
            f"HP: {int(stats.get('hp', 100))}   "
            f"CELLS: {int(stats.get('cells', 0))}   "
            f"FPS: {self.clock.get_fps():4.1f}"
        )
        self.screen.blit(self.font_md.render(status, True, self.WARN), (16, 678))

        # Right-hand live neural dashboard
        rx = 752
        rw = self.width - rx - 16
        self._draw_feature_grid(pygame.Rect(rx, 46, rw, 200), cnn_obs, feat_maps)
        self._draw_action_probs(pygame.Rect(rx, 260, rw, 252), action_probs, active_set)
        self._draw_reward_curve(pygame.Rect(rx, 526, rw, 176))

        pygame.display.flip()
        if target_fps > 0:
            self.clock.tick(target_fps)
        return True

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.pygame.quit()
