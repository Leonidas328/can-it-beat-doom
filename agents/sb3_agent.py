"""Stable-Baselines3 backend supporting PPO and DQN with checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from core.adapter import GameAdapter
from core.config import GameConfig, load_adapter, load_game_config


class _GameEnvFactory:
    """Picklable factory required for SubprocVecEnv on Windows (spawn)."""

    def __init__(self, game_name: str, env_kwargs: dict[str, Any]) -> None:
        self.game_name = game_name
        self.env_kwargs = env_kwargs

    def __call__(self) -> Any:
        cfg = load_game_config(self.game_name)
        adapter = load_adapter(cfg)
        return adapter.make_env(self.env_kwargs, render_mode=None)

ALGORITHMS = {
    "ppo": PPO,
    "dqn": DQN,
}


def _model_path(run_dir: Path, algo: str) -> Path:
    return run_dir / f"{algo}_latest.zip"


def train_sb3(
    cfg: GameConfig,
    adapter: GameAdapter,
    total_timesteps: int | None = None,
    resume: bool = False,
) -> Path:
    algo = cfg.backend
    if algo not in ALGORITHMS:
        raise ValueError(f"Unsupported SB3 backend '{algo}'. Choose from {list(ALGORITHMS)}")
    algo_cls = ALGORITHMS[algo]

    algo_cfg: dict[str, Any] = dict(getattr(cfg, algo))
    policy = algo_cfg.pop("policy", "MlpPolicy")
    n_envs = int(cfg.training.get("n_envs", 4 if algo == "ppo" else 1))
    steps = int(total_timesteps or cfg.training.get("total_timesteps", 50_000))
    save_freq = int(cfg.training.get("save_freq", 10_000))
    eval_freq = int(cfg.training.get("eval_freq", 10_000))
    device = cfg.training.get("device", "auto")

    run_dir = cfg.run_dir / algo
    ckpt_dir = run_dir / "checkpoints"
    best_dir = run_dir / "best"
    tb_dir = run_dir / "tb"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    use_subproc = bool(cfg.training.get("subproc", n_envs > 1))
    vec_cls = SubprocVecEnv if (use_subproc and n_envs > 1) else DummyVecEnv
    vec_env = make_vec_env(
        _GameEnvFactory(cfg.name, dict(cfg.env_kwargs)),
        n_envs=n_envs,
        vec_env_cls=vec_cls,
    )
    eval_env = Monitor(adapter.make_env(cfg.env_kwargs, render_mode=None))

    latest_path = _model_path(run_dir, algo)
    if resume and latest_path.is_file():
        print(f"[sb3:{algo}] Resuming from {latest_path}")
        model = algo_cls.load(latest_path, env=vec_env, device=device)
    else:
        model = algo_cls(
            policy,
            vec_env,
            verbose=1,
            tensorboard_log=str(tb_dir),
            device=device,
            **algo_cfg,
        )

    callbacks = CallbackList(
        [
            CheckpointCallback(
                save_freq=max(save_freq // n_envs, 1),
                save_path=str(ckpt_dir),
                name_prefix=algo,
            ),
            EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                log_path=str(run_dir / "eval_logs"),
                eval_freq=max(eval_freq // n_envs, 1),
                deterministic=True,
                render=False,
            ),
        ]
    )

    model.learn(total_timesteps=steps, callback=callbacks, reset_num_timesteps=not resume)
    model.save(str(latest_path))
    vec_env.close()
    eval_env.close()
    print(f"[sb3:{algo}] Saved model to {latest_path}")
    return latest_path


def eval_sb3(
    cfg: GameConfig,
    adapter: GameAdapter,
    model_path: str | None = None,
    episodes: int = 5,
    render: bool = False,
    watch: bool = False,
    watch_fps: int = 30,
) -> tuple[float, float]:
    algo = cfg.backend
    algo_cls = ALGORITHMS[algo]
    run_dir = cfg.run_dir / algo

    path = Path(model_path) if model_path else (run_dir / "best" / "best_model.zip")
    if not path.is_file():
        path = _model_path(run_dir, algo)
    if not path.is_file():
        raise FileNotFoundError(f"No trained {algo} model found for '{cfg.name}' in {run_dir}")

    rm = "rgb_array" if watch else ("human" if render else None)
    env = Monitor(adapter.make_env(cfg.env_kwargs, render_mode=rm))
    model = algo_cls.load(path, env=env)
    if watch:
        from core.visualizer import AgentStreamViewer

        labels = list(getattr(env.unwrapped, "action_labels", None) or cfg.neat.get("action_labels") or [])
        viewer = AgentStreamViewer(
            title=f"{cfg.name.upper()} — {algo.upper()} Live",
            action_labels=labels,
        )
        rewards: list[float] = []
        try:
            for ep in range(episodes):
                obs, _ = env.reset()
                ep_rew = 0.0
                step_idx = 0
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, r, terminated, truncated, info = env.step(action)
                    ep_rew += float(r)
                    step_idx += 1
                    active_vis: Any = (
                        [i for i, v in enumerate(np.asarray(action).ravel()) if int(v) != 0]
                        if np.asarray(action).ndim >= 1
                        else int(action)
                    )
                    keep = viewer.render_frame(
                        frame_rgb=env.render(),
                        active_action=active_vis,
                        stats={
                            "title": f"{cfg.name.upper()} {algo.upper()}",
                            "ep": ep + 1,
                            "episodes": episodes,
                            "step": step_idx,
                            "ep_reward": ep_rew,
                            "kills": info.get("kills", 0),
                            "hp": info.get("hp", 100),
                            "cells": info.get("cells", 0),
                        },
                        target_fps=watch_fps,
                    )
                    done = terminated or truncated
                    if not keep:
                        break
                rewards.append(ep_rew)
                print(f"[sb3:{algo}] episode {ep + 1}/{episodes}: reward={ep_rew:.2f}")
                if viewer.closed:
                    break
        finally:
            viewer.close()
        mean_reward = float(np.mean(rewards)) if rewards else 0.0
        std_reward = float(np.std(rewards)) if rewards else 0.0
    elif render:
        import time

        frame_skip = int(cfg.env_kwargs.get("frame_skip", 1))
        step_delay = frame_skip / 35.0
        rewards: list[float] = []
        for ep in range(episodes):
            obs, _ = env.reset()
            ep_rew = 0.0
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, terminated, truncated, _ = env.step(action)
                ep_rew += float(r)
                time.sleep(step_delay)
                done = terminated or truncated
            print(f"[sb3:{algo}] episode {ep + 1}/{episodes}: reward={ep_rew:.2f}")
            rewards.append(ep_rew)
        mean_reward, std_reward = float(np.mean(rewards)), float(np.std(rewards))
    else:
        mean_reward, std_reward = evaluate_policy(
            model, env, n_eval_episodes=episodes, deterministic=True, render=False
        )
    env.close()
    print(
        f"[sb3:{algo}] {cfg.name} ({path.name}): "
        f"mean_reward={float(np.mean(mean_reward)):.2f} +/- {float(np.mean(std_reward)):.2f} "
        f"over {episodes} episodes"
    )
    return float(mean_reward), float(std_reward)
