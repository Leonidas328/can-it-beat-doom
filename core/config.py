"""Per-game YAML configuration loader and registry."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .adapter import GameAdapter

ROOT_DIR = Path(__file__).resolve().parent.parent
GAMES_DIR = ROOT_DIR / "games"
RUNS_DIR = ROOT_DIR / "runs"


@dataclass
class GameConfig:
    name: str
    adapter_path: Path
    config_path: Path
    backend: str = "ppo"  # "ppo" | "dqn" | "neat"
    env_kwargs: dict[str, Any] = field(default_factory=dict)
    ppo: dict[str, Any] = field(default_factory=dict)
    dqn: dict[str, Any] = field(default_factory=dict)
    neat: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.name


def load_game_config(game_name: str) -> GameConfig:
    game_dir = GAMES_DIR / game_name
    config_path = game_dir / "config.yaml"
    adapter_path = game_dir / "adapter.py"

    if not game_dir.is_dir():
        available = list_games()
        raise FileNotFoundError(
            f"Game '{game_name}' not found in {GAMES_DIR}. Available: {available}"
        )
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.yaml for game '{game_name}': {config_path}")
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing adapter.py for game '{game_name}': {adapter_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return GameConfig(
        name=raw.get("name", game_name),
        adapter_path=adapter_path,
        config_path=config_path,
        backend=str(raw.get("backend", "ppo")).lower(),
        env_kwargs=raw.get("env_kwargs") or {},
        ppo=raw.get("ppo") or {},
        dqn=raw.get("dqn") or {},
        neat=raw.get("neat") or {},
        training=raw.get("training") or {},
    )


def load_adapter(cfg: GameConfig) -> GameAdapter:
    spec = importlib.util.spec_from_file_location(f"games.{cfg.name}.adapter", cfg.adapter_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load adapter module from {cfg.adapter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if hasattr(module, "ADAPTER"):
        return module.ADAPTER
    for obj in vars(module).values():
        if isinstance(obj, type) and issubclass(obj, GameAdapter) and obj is not GameAdapter:
            return obj()
    raise ImportError(f"{cfg.adapter_path} must define a GameAdapter subclass or ADAPTER instance.")


def list_games() -> list[str]:
    if not GAMES_DIR.is_dir():
        return []
    return sorted(
        p.name
        for p in GAMES_DIR.iterdir()
        if p.is_dir() and not p.name.startswith("_") and (p / "config.yaml").is_file()
    )
