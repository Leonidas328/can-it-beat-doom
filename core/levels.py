"""Player Level registry for hot-swappable AI skill tiers.

Stores promoted checkpoints under `runs/<game>/<algo>/levels/` with metadata
in `index.json` so you can switch between L1 Rookie -> L2 Scout -> ... live
inside the MarI/O overlay while watching Doom.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

LEVEL_NAMES = [
    "Rookie",
    "Scout",
    "Trooper",
    "Veteran",
    "Slayer",
    "Nightmare",
    "Ultra",
    "DoomGod",
    "Legend",
]


def _level_title(level_num: int) -> str:
    if 1 <= level_num <= len(LEVEL_NAMES):
        return LEVEL_NAMES[level_num - 1]
    return f"Tier{level_num}"


def _levels_dir(run_dir: Path) -> Path:
    d = run_dir / "levels"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index_path(run_dir: Path) -> Path:
    return _levels_dir(run_dir) / "index.json"


def load_levels(run_dir: Path) -> list[dict[str, Any]]:
    idx = _index_path(run_dir)
    if not idx.is_file():
        return []
    try:
        data = json.loads(idx.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [entry for entry in data if Path(entry.get("path", "")).is_file()]
    except Exception:
        pass
    return []


def save_levels(run_dir: Path, levels: list[dict[str, Any]]) -> None:
    _index_path(run_dir).write_text(json.dumps(levels, indent=2), encoding="utf-8")


def _fmt_steps(steps: int) -> str:
    if steps >= 1_000_000:
        return f"{steps / 1_000_000:.2f}M".replace(".00M", "M")
    if steps >= 1_000:
        return f"{steps // 1_000}k"
    return str(steps)


def promote_level(
    run_dir: Path,
    source_model: Path,
    steps: int,
    mean_reward: float,
    avg_kills: float = 0.0,
    avg_cells: float = 0.0,
    min_gain_pct: float = 0.12,
    force: bool = False,
) -> dict[str, Any] | None:
    """Promote `source_model` into a new Player Level if it meaningfully beats the top tier."""
    levels = load_levels(run_dir)
    if not force and levels:
        top_rew = max(float(l.get("mean_reward", float("-inf"))) for l in levels)
        threshold = top_rew + max(6.0, abs(top_rew) * min_gain_pct)
        if mean_reward < threshold:
            return None

    level_num = len(levels) + 1
    title = _level_title(level_num)
    filename = f"L{level_num}_{title}_{_fmt_steps(steps)}.zip"
    dst = _levels_dir(run_dir) / filename
    shutil.copy2(source_model, dst)

    entry: dict[str, Any] = {
        "level": level_num,
        "name": title,
        "label": f"L{level_num} {title}",
        "steps": int(steps),
        "steps_label": _fmt_steps(steps),
        "mean_reward": round(float(mean_reward), 2),
        "avg_kills": round(float(avg_kills), 2),
        "avg_cells": round(float(avg_cells), 1),
        "path": str(dst),
        "promoted_at": datetime.now().isoformat(timespec="seconds"),
    }
    levels.append(entry)
    save_levels(run_dir, levels)
    return entry


def prune_rolling_checkpoints(ckpt_dir: Path, keep_last: int = 3) -> None:
    """Keep only the newest `keep_last` rolling checkpoints to prevent disk bloat overnight."""
    if not ckpt_dir.is_dir():
        return
    files = sorted(ckpt_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[keep_last:]:
        try:
            stale.unlink()
        except OSError:
            pass
