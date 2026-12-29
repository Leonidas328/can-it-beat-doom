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
    """Authentic MarI/O-style fullscreen gameplay with neural overlay on top."""

    BG = (10, 10, 14)
    TEXT = (245, 248, 255)
    MUTED = (165, 175, 195)
    POS = (60, 255, 110)
    NEG = (255, 65, 65)
    WARN = (255, 225, 80)

    def __init__(
        self,
        title: str = "DOOM/IO — Live Neural Overlay",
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
        self.font_hud = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_btn = pygame.font.SysFont("consolas", 16, bold=True)
        self.font_sm = pygame.font.SysFont("consolas", 13)
        self.action_labels = action_labels or []
        self.closed = False
        self.max_reward = float("-inf")

    def _draw_mario_overlay(
        self,
        cnn_obs: np.ndarray | None,
        feat_maps: np.ndarray | None,
        action_probs: list[float] | None,
        active_set: set[int],
    ) -> None:
        """Crisp, uncluttered MarI/O overlay pinned strictly to top-left/top-right
        so the Doom crosshair and combat center remain 100% unobstructed.
        """
        pygame = self.pygame

        labels = self.action_labels
        n_out = len(action_probs) if action_probs else len(labels)
        card_h = max(178, 32 + n_out * 18)

        # 1. Clean semi-transparent backing ONLY behind the top-left sensor + net
        card = pygame.Surface((468, card_h), pygame.SRCALPHA)
        card.fill((8, 10, 14, 155))
        self.screen.blit(card, (16, 48))
        pygame.draw.rect(self.screen, (70, 80, 98), (16, 48, 468, card_h), 1)

        # Input vision grid (12x9, high-contrast retro sensor squares)
        grid_cols, grid_rows = 12, 9
        cell = 15
        gx0, gy0 = 28, 60
        in_pts: list[tuple[int, int]] = []
        in_vals: list[float] = []

        if cnn_obs is not None:
            arr = np.asarray(cnn_obs, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[-1]
            # Auto-contrast stretch so walls, corridors, and silhouettes pop cleanly
            lo, hi = float(arr.min()), float(arr.max())
            if hi - lo > 1.0:
                arr = (arr - lo) / (hi - lo)
            else:
                arr = arr / 255.0
            h, w = arr.shape[:2]
            for r in range(grid_rows):
                y1, y2 = int(r * h / grid_rows), max(int((r + 1) * h / grid_rows), int(r * h / grid_rows) + 1)
                for c in range(grid_cols):
                    x1, x2 = int(c * w / grid_cols), max(int((c + 1) * w / grid_cols), int(c * w / grid_cols) + 1)
                    v = float(np.clip(arr[y1:y2, x1:x2].mean(), 0.0, 1.0))
                    in_vals.append(v)
                    px, py = gx0 + c * cell, gy0 + r * cell
                    shade = int(18 + v * 232)
                    pygame.draw.rect(self.screen, (shade, shade, min(255, shade + 10)), (px, py, cell - 1, cell - 1))
                    in_pts.append((px + cell // 2, py + cell // 2))
            pygame.draw.rect(
                self.screen, (235, 240, 248), (gx0 - 2, gy0 - 2, grid_cols * cell + 3, grid_rows * cell + 3), 2
            )

        # Hidden nodes (clean vertical column inside top-left card)
        hid_pts: list[tuple[int, int]] = []
        hid_vals: list[float] = []
        hx = 290
        if feat_maps is not None and feat_maps.ndim == 3:
            n_hid = min(8, feat_maps.shape[0])
            for i in range(n_hid):
                fm = feat_maps[i]
                hv = float(np.clip(fm.mean() / max(1e-4, float(fm.max())), 0.0, 1.0))
                hy = 66 + int(i * (138 / max(1, n_hid - 1)))
                hid_pts.append((hx, hy))
                hid_vals.append(hv)

        # Output action nodes inside right edge of the top-left card
        ox = 388
        out_pts: list[tuple[int, int]] = []
        span_out = card_h - 32
        for i in range(n_out):
            oy = 62 + int(i * (span_out / max(1, n_out - 1)))
            out_pts.append((ox, oy))

        # Sparse, razor-sharp MarI/O connections (strongest signals only -> zero spaghetti)
        if in_pts and hid_pts:
            top_in = sorted(range(len(in_vals)), key=lambda i: abs(in_vals[i] - 0.5), reverse=True)[:16]
            for hi_i, (hpx, hpy) in enumerate(hid_pts):
                if hid_vals[hi_i] < 0.04:
                    continue
                for k in range(2):
                    ii = top_in[(hi_i * 2 + k) % len(top_in)]
                    ipx, ipy = in_pts[ii]
                    col = (52, 235, 118) if in_vals[ii] >= 0.45 else (238, 68, 76)
                    pygame.draw.line(self.screen, col, (ipx, ipy), (hpx, hpy), 1)

        if hid_pts and out_pts:
            for oi, (opx, opy) in enumerate(out_pts):
                on = oi in active_set
                if not on:
                    continue
                for hi_i, (hpx, hpy) in enumerate(hid_pts):
                    if hid_vals[hi_i] >= 0.04 and (hi_i + oi) % 2 == 0:
                        pygame.draw.line(self.screen, (60, 255, 128), (hpx, hpy), (opx - 7, opy), 2)

        # Crisp hidden squares
        for (hpx, hpy), hv in zip(hid_pts, hid_vals):
            shade = int(45 + hv * 210)
            pygame.draw.rect(self.screen, (shade, shade, shade), (hpx - 5, hpy - 5, 10, 10))
            pygame.draw.rect(self.screen, (15, 18, 24), (hpx - 5, hpy - 5, 10, 10), 1)

        # Crisp MarI/O output button column (inside card right side)
        for i, (opx, opy) in enumerate(out_pts):
            on = i in active_set
            name = labels[i] if i < len(labels) else f"A{i}"
            pygame.draw.rect(
                self.screen,
                (60, 255, 120) if on else (28, 32, 42),
                (opx - 6, opy - 6, 12, 12),
            )
            pygame.draw.rect(
                self.screen,
                (255, 255, 255) if on else (105, 114, 132),
                (opx - 6, opy - 6, 12, 12),
                1,
            )
            txt = self.font_sm.render(name, True, (255, 255, 255) if on else (130, 140, 160))
            self.screen.blit(txt, (opx + 12, opy - 7))

        # Sensor caption
        cap = self.font_sm.render("VISION 12x9", True, (165, 175, 195))
        self.screen.blit(cap, (gx0, gy0 + grid_rows * cell + 3))

    def render_frame(
        self,
        frame_rgb: np.ndarray | None,
        active_action: Any,
        stats: dict[str, Any],
        target_fps: int = 9,
        cnn_obs: np.ndarray | None = None,
        feat_maps: np.ndarray | None = None,
        action_probs: list[float] | None = None,
    ) -> bool | str | int:
        """Draw one frame. Returns False to quit, int (1..9) or 'prev'/'next' on level hot-swap, else True."""
        pygame = self.pygame
        action_signal: bool | str | int = True
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self.closed = True
                return False
            if event.type == pygame.KEYDOWN:
                if pygame.K_1 <= event.key <= pygame.K_9:
                    action_signal = event.key - pygame.K_0
                elif pygame.K_KP1 <= event.key <= pygame.K_KP9:
                    action_signal = event.key - pygame.K_KP1 + 1
                elif event.key in (pygame.K_LEFTBRACKET, pygame.K_LEFT, pygame.K_DOWN):
                    action_signal = "prev"
                elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_RIGHT, pygame.K_UP):
                    action_signal = "next"

        rew = float(stats.get("ep_reward", 0.0))
        if rew > self.max_reward:
            self.max_reward = rew

        self.screen.fill(self.BG)

        # Fullscreen Doom gameplay (true MarI/O framing!)
        if frame_rgb is not None and frame_rgb.ndim == 3:
            surf = pygame.surfarray.make_surface(np.transpose(frame_rgb, (1, 0, 2)))
            self.screen.blit(pygame.transform.smoothscale(surf, (self.width, self.height)), (0, 0))

        active_set = (
            set(active_action)
            if isinstance(active_action, (list, tuple, set))
            else ({active_action} if active_action is not None else set())
        )

        # MarI/O translucent neural network overlay on top of gameplay
        self._draw_mario_overlay(cnn_obs, feat_maps, action_probs, active_set)

        # Top slim retro HUD bar
        bar = pygame.Surface((self.width, 38), pygame.SRCALPHA)
        bar.fill((0, 0, 0, 190))
        self.screen.blit(bar, (0, 0))
        lvl_str = str(stats.get("level_label") or "")
        prefix = f"[{lvl_str}]   " if lvl_str else ""
        hud = (
            f"{prefix}EP {stats.get('ep', 1)}/{stats.get('episodes', 1)}   "
            f"Fitness: {rew:6.1f}   Max: {self.max_reward:6.1f}   "
            f"Kills: {int(stats.get('kills', 0))}   HP: {int(stats.get('hp', 100))}   "
            f"Cells: {int(stats.get('cells', 0))}"
        )
        self.screen.blit(self.font_hud.render(hud, True, self.TEXT), (18, 8))
        hint_text = "1-9 / [ ] switch lvl  |  ESC quit" if lvl_str else "ESC quit"
        hint = self.font_sm.render(hint_text, True, self.MUTED)
        self.screen.blit(hint, (self.width - hint.get_width() - 16, 12))

        # Optional level-swap banner flash
        banner = stats.get("banner")
        if banner:
            b_surf = self.font_hud.render(str(banner), True, self.WARN)
            bw = b_surf.get_width() + 36
            b_rect = pygame.Rect((self.width - bw) // 2, self.height - 84, bw, 42)
            bg_b = pygame.Surface((b_rect.w, b_rect.h), pygame.SRCALPHA)
            bg_b.fill((0, 0, 0, 210))
            self.screen.blit(bg_b, b_rect.topleft)
            pygame.draw.rect(self.screen, self.WARN, b_rect, width=2, border_radius=6)
            self.screen.blit(b_surf, (b_rect.x + 18, b_rect.y + 10))

        pygame.display.flip()
        if target_fps > 0:
            self.clock.tick(target_fps)
        return action_signal

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.pygame.quit()
