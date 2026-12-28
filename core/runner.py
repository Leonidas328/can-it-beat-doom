"""Unified runner dispatching train/eval calls to the configured agent backend."""

from __future__ import annotations

from pathlib import Path

from agents import eval_neat, eval_sb3, train_neat, train_sb3
from core.config import load_adapter, load_game_config


def run_train(
    game: str,
    backend_override: str | None = None,
    timesteps: int | None = None,
    generations: int | None = None,
    resume: bool = False,
    resume_checkpoint: str | None = None,
    watch: bool = False,
    watch_fps: int = 30,
) -> Path:
    cfg = load_game_config(game)
    if backend_override:
        cfg.backend = backend_override.lower()
    adapter = load_adapter(cfg)

    if cfg.backend in ("ppo", "dqn"):
        return train_sb3(cfg, adapter, total_timesteps=timesteps, resume=resume)
    if cfg.backend == "neat":
        return train_neat(
            cfg,
            adapter,
            generations=generations,
            resume_checkpoint=resume_checkpoint,
            watch=watch,
            watch_fps=watch_fps,
        )
    raise ValueError(f"Unknown backend '{cfg.backend}'. Use one of: ppo, dqn, neat.")


def run_eval(
    game: str,
    backend_override: str | None = None,
    model_path: str | None = None,
    episodes: int = 5,
    render: bool = False,
    watch: bool = False,
    watch_fps: int = 30,
) -> float:
    cfg = load_game_config(game)
    if backend_override:
        cfg.backend = backend_override.lower()
    adapter = load_adapter(cfg)

    if cfg.backend in ("ppo", "dqn"):
        mean_reward, _ = eval_sb3(
            cfg,
            adapter,
            model_path=model_path,
            episodes=episodes,
            render=render,
            watch=watch,
            watch_fps=watch_fps,
        )
        return mean_reward
    if cfg.backend == "neat":
        return eval_neat(
            cfg, adapter, genome_path=model_path, episodes=episodes, render=render
        )
    raise ValueError(f"Unknown backend '{cfg.backend}'. Use one of: ppo, dqn, neat.")
