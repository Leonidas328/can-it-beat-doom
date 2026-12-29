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
from core.config import GameConfig
from core.env_factory import GameEnvFactory
from core.levels import load_levels, promote_level, prune_rolling_checkpoints

ALGORITHMS = {
    "ppo": PPO,
    "dqn": DQN,
}


def _get_algo_cls(algo: str) -> Any:
    if algo in ALGORITHMS:
        return ALGORITHMS[algo]
    if algo == "recurrent_ppo":
        from sb3_contrib import RecurrentPPO

        return RecurrentPPO
    raise ValueError(f"Unsupported SB3 backend '{algo}'. Choose from: ppo, dqn, recurrent_ppo")


def _is_recurrent(algo: str) -> bool:
    return algo == "recurrent_ppo"


def _algo_cfg_dict(cfg: GameConfig, algo: str) -> dict[str, Any]:
    return dict(cfg.ppo if algo == "recurrent_ppo" else getattr(cfg, algo))


def _model_path(run_dir: Path, algo: str) -> Path:
    return run_dir / f"{algo}_latest.zip"


def train_sb3(
    cfg: GameConfig,
    adapter: GameAdapter,
    total_timesteps: int | None = None,
    resume: bool = False,
    lr_override: float | None = None,
) -> Path:
    algo = cfg.backend
    algo_cls = _get_algo_cls(algo)

    algo_cfg: dict[str, Any] = _algo_cfg_dict(cfg, algo)
    if lr_override is not None:
        algo_cfg["learning_rate"] = float(lr_override)
    policy = algo_cfg.pop("policy", "MlpPolicy")
    n_envs = int(cfg.training.get("n_envs", 4 if algo in ("ppo", "recurrent_ppo") else 1))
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
        GameEnvFactory(cfg.name, dict(cfg.env_kwargs)),
        n_envs=n_envs,
        vec_env_cls=vec_cls,
    )

    latest_path = _model_path(run_dir, algo)
    if resume and latest_path.is_file():
        print(f"[sb3:{algo}] Resuming from {latest_path} with tuned hyperparams: {algo_cfg}")
        model = algo_cls.load(latest_path, env=vec_env, device=device)
        # Apply updated PPO/DQN hyperparams cleanly when resuming.
        for key in ("n_epochs", "target_kl", "ent_coef", "gamma"):
            if key in algo_cfg and hasattr(model, key):
                setattr(model, key, algo_cfg[key])
        if "clip_range" in algo_cfg and hasattr(model, "clip_range"):
            cr = float(algo_cfg["clip_range"])
            model.clip_range = lambda _: cr
        if "learning_rate" in algo_cfg:
            lr = float(algo_cfg["learning_rate"])
            model.learning_rate = lr
            model.lr_schedule = lambda _: lr
    else:
        model = algo_cls(
            policy,
            vec_env,
            verbose=1,
            tensorboard_log=str(tb_dir),
            device=device,
            **algo_cfg,
        )

    cb_list: list[Any] = [
        CheckpointCallback(
            save_freq=max(save_freq // n_envs, 1),
            save_path=str(ckpt_dir),
            name_prefix=algo,
        )
    ]
    eval_env = None
    if eval_freq > 0:
        eval_env = Monitor(adapter.make_env(cfg.env_kwargs, render_mode=None))
        cb_list.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(best_dir),
                log_path=str(run_dir / "eval_logs"),
                eval_freq=max(eval_freq // n_envs, 1),
                deterministic=True,
                render=False,
            )
        )
    callbacks = CallbackList(cb_list)

    model.learn(total_timesteps=steps, callback=callbacks, reset_num_timesteps=not resume)
    model.save(str(latest_path))
    vec_env.close()
    if eval_env is not None:
        eval_env.close()
    print(f"[sb3:{algo}] Saved model to {latest_path}")
    return latest_path


def _inspect_ppo_step(
    model: Any, obs: Any, lstm_states: Any = None, episode_starts: Any = None
) -> tuple[np.ndarray | None, list[float] | None]:
    """Extract live CNN feature maps and action probabilities for visualization."""
    try:
        import torch

        with torch.no_grad():
            obs_t, _ = model.policy.obs_to_tensor(obs)
            fe = model.policy.features_extractor
            feat_maps = None
            cnn_mod = getattr(fe, "cnn", None)
            img_in = obs_t["image"] if isinstance(obs_t, dict) and "image" in obs_t else obs_t
            if cnn_mod is None and hasattr(fe, "extractors") and "image" in fe.extractors:
                cnn_mod = getattr(fe.extractors["image"], "cnn", None)
            if cnn_mod is not None and img_in.ndim == 4:
                x = img_in.float() / 255.0 if img_in.dtype == torch.uint8 else img_in.float()
                for layer in cnn_mod:
                    x = layer(x)
                    if isinstance(layer, torch.nn.ReLU) and x.ndim == 4:
                        feat_maps = x[0].detach().cpu().numpy()
                if feat_maps is not None:
                    order = np.argsort(feat_maps.mean(axis=(1, 2)))[::-1][:12]
                    feat_maps = feat_maps[order]

            probs = None
            if hasattr(model.policy, "get_distribution") and lstm_states is None:
                dist = model.policy.get_distribution(obs_t)
                inner = getattr(dist, "distribution", None)
                if inner is not None and hasattr(inner, "probs"):
                    probs = inner.probs[0].detach().cpu().numpy().ravel().tolist()
                elif inner is not None and isinstance(inner, list):
                    probs = [float(d.probs[0, 1].item()) for d in inner]
        return feat_maps, probs
    except Exception:
        return None, None


def _benchmark_model(
    model: Any,
    env: Any,
    episodes: int = 6,
    deterministic: bool = False,
    recurrent: bool = False,
) -> tuple[float, float, float]:
    rews: list[float] = []
    kills: list[float] = []
    cells: list[float] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        r_sum, k, c = 0.0, 0.0, 0.0
        lstm_states = None
        ep_start = np.ones((1,), dtype=bool)
        while not done:
            if recurrent:
                action, lstm_states = model.predict(
                    obs, state=lstm_states, episode_start=ep_start, deterministic=deterministic
                )
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(action)
            ep_start = np.array([term or trunc], dtype=bool)
            r_sum += float(r)
            k = max(k, float(info.get("kills", 0.0)))
            c = max(c, float(info.get("cells", 0.0)))
            done = term or trunc
        rews.append(r_sum)
        kills.append(k)
        cells.append(c)
    return float(np.mean(rews)), float(np.mean(kills)), float(np.mean(cells))


def train_sb3_forever(
    cfg: GameConfig,
    adapter: GameAdapter,
    chunk_steps: int = 250_000,
    eval_episodes: int = 6,
    min_lr: float = 2e-5,
    lr_decay: float = 0.85,
    max_hours: float = 0.0,
) -> None:
    """Continuous overnight PPO/DQN training with auto-level promotion & LR decay."""
    import time
    from datetime import datetime

    algo = cfg.backend
    algo_cls = _get_algo_cls(algo)
    recurrent = _is_recurrent(algo)

    run_dir = cfg.run_dir / algo
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "overnight.log"
    ckpt_dir = run_dir / "checkpoints"
    latest_path = _model_path(run_dir, algo)

    start_ts = time.time()
    best_rew = float("-inf")
    existing = load_levels(run_dir)
    if existing:
        best_rew = max(float(l.get("mean_reward", float("-inf"))) for l in existing)
    plateau_chunks = 0
    chunk_idx = 0

    def _log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    base_lr = float(_algo_cfg_dict(cfg, algo).get("learning_rate", 1e-4))
    cur_lr = base_lr
    _log(
        f"OVERNIGHT START game={cfg.name} algo={algo} chunk={chunk_steps} "
        f"lr={cur_lr} min_lr={min_lr} best_rew={best_rew:.2f} max_hours={max_hours}"
    )

    try:
        while True:
            if max_hours > 0 and (time.time() - start_ts) >= max_hours * 3600.0:
                _log(f"Reached max_hours={max_hours}. Stopping cleanly.")
                break

            chunk_idx += 1
            resume = latest_path.is_file()
            _log(f"--- Chunk {chunk_idx} start (steps+={chunk_steps}, lr={cur_lr:.2e}, resume={resume}) ---")
            # Run each chunk in a fresh Python subprocess so every chunk gets a clean
            # CUDA context and releases all GPU/RAM cleanly (prevents poisoned-context retry loops).
            import subprocess
            import sys

            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve().parent.parent / "cli.py"),
                "train",
                "--game",
                cfg.name,
                "--backend",
                algo,
                "--timesteps",
                str(chunk_steps),
                "--lr",
                f"{cur_lr:.8g}",
            ]
            if resume:
                cmd.append("--resume")
            try:
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    _log(f"ERROR during chunk {chunk_idx}: subprocess exited with code {proc.returncode}. Retrying in 15s...")
                    time.sleep(15)
                    continue
            except Exception as exc:
                _log(f"ERROR during chunk {chunk_idx}: {exc}. Retrying in 15s...")
                time.sleep(15)
                continue

            # Evaluate latest checkpoint honestly (stochastic matches live play)
            eval_env = adapter.make_env(cfg.env_kwargs, render_mode=None)
            model = algo_cls.load(latest_path)
            total_steps = int(getattr(model, "num_timesteps", chunk_idx * chunk_steps))
            mean_rew, avg_kills, avg_cells = _benchmark_model(
                model, eval_env, episodes=eval_episodes, deterministic=False, recurrent=recurrent
            )
            eval_env.close()

            promoted = promote_level(
                run_dir,
                latest_path,
                steps=total_steps,
                mean_reward=mean_rew,
                avg_kills=avg_kills,
                avg_cells=avg_cells,
            )
            if promoted:
                best_rew = max(best_rew, mean_rew)
                plateau_chunks = 0
                _log(
                    f"PROMOTED {promoted['label']} ({promoted['steps_label']})! "
                    f"rew={mean_rew:.2f} kills={avg_kills:.2f} cells={avg_cells:.1f}"
                )
            else:
                if mean_rew > best_rew:
                    best_rew = mean_rew
                    plateau_chunks = 0
                else:
                    plateau_chunks += 1
                _log(
                    f"Chunk {chunk_idx} done: steps={total_steps} "
                    f"rew={mean_rew:.2f} kills={avg_kills:.2f} cells={avg_cells:.1f} "
                    f"(best={best_rew:.2f}, plateau={plateau_chunks})"
                )
                if plateau_chunks >= 2 and cur_lr > min_lr:
                    cur_lr = max(min_lr, cur_lr * lr_decay)
                    plateau_chunks = 0
                    _log(f"Plateau detected -> lowering learning_rate to {cur_lr:.2e}")

            prune_rolling_checkpoints(ckpt_dir, keep_last=3)
    except KeyboardInterrupt:
        _log("Stopped cleanly by user (Ctrl+C). All promoted levels & latest model saved.")


def eval_sb3(
    cfg: GameConfig,
    adapter: GameAdapter,
    model_path: str | None = None,
    episodes: int = 5,
    render: bool = False,
    watch: bool = False,
    watch_fps: int = 0,
    level: int | None = None,
) -> tuple[float, float]:
    algo = cfg.backend
    algo_cls = _get_algo_cls(algo)
    recurrent = _is_recurrent(algo)
    run_dir = cfg.run_dir / algo
    levels = load_levels(run_dir)

    latest = _model_path(run_dir, algo)
    best = run_dir / "best" / "best_model.zip"
    active_lvl_idx = -1
    if model_path:
        path = Path(model_path)
    elif level is not None and levels:
        match = [i for i, l in enumerate(levels) if int(l.get("level", -1)) == level]
        if not match:
            raise FileNotFoundError(f"Level {level} not found. Available: {[l['label'] for l in levels]}")
        active_lvl_idx = match[0]
        path = Path(levels[active_lvl_idx]["path"])
    elif latest.is_file() and best.is_file():
        # Prefer whichever checkpoint was trained more recently (avoids stale best_model.zip
        # left over from an earlier run with a different observation space or eval_freq=0).
        path = latest if latest.stat().st_mtime >= best.stat().st_mtime else best
    elif latest.is_file():
        path = latest
    else:
        path = best
    if not path.is_file():
        raise FileNotFoundError(f"No trained {algo} model found for '{cfg.name}' in {run_dir}")

    if active_lvl_idx < 0 and levels:
        active_lvl_idx = len(levels) - 1

    rm = "rgb_array" if watch else ("human" if render else None)
    env = Monitor(adapter.make_env(cfg.env_kwargs, render_mode=rm))
    model_cache: dict[str, Any] = {str(path): algo_cls.load(path, env=env)}
    model = model_cache[str(path)]
    if watch:
        import time

        from core.visualizer import AgentStreamViewer

        # Run the viewer/event loop at silky 165 Hz while keeping true 1.0x Doom speed!
        # ViZDoom runs natively at 35 tics/s, and the trained policy decides every `train_skip` tics.
        train_skip = max(1, int(cfg.env_kwargs.get("frame_skip", 4)))
        watch_kwargs = dict(cfg.env_kwargs)
        watch_kwargs["frame_skip"] = 1
        watch_kwargs["stall_steps"] = int(cfg.env_kwargs.get("stall_steps", 60)) * train_skip
        env.close()
        env = Monitor(adapter.make_env(watch_kwargs, render_mode="rgb_array"))

        # Reload model against the watch env (same obs/action space, just frame_skip=1).
        model_cache = {str(path): algo_cls.load(path, env=env)}
        model = model_cache[str(path)]

        display_hz = watch_fps if watch_fps > 0 else 165
        tic_period = 1.0 / 35.0  # exact 1.0x real-time Doom tic rate

        labels = list(getattr(env.unwrapped, "action_labels", None) or cfg.neat.get("action_labels") or [])
        viewer = AgentStreamViewer(
            title=f"{cfg.name.upper()} — {algo.upper()} Live Neural Stream (165Hz)",
            action_labels=labels,
        )
        if levels:
            print("[levels] Hot-swap keys: 1-9 (or Numpad), [ / ], Left / Right, Up / Down", flush=True)
            for lv in levels:
                print(f"   [{lv['level']}] {lv['label']} ({lv['steps_label']} | {lv['mean_reward']:.1f} rew)", flush=True)

        rewards: list[float] = []
        banner_text: str | None = None
        banner_until = 0.0

        def _switch_to(idx: int) -> None:
            nonlocal active_lvl_idx, model, banner_text, banner_until
            if not levels or idx < 0 or idx >= len(levels):
                return
            entry = levels[idx]
            p_str = str(entry["path"])
            if p_str not in model_cache:
                model_cache[p_str] = algo_cls.load(p_str, env=env)
            model = model_cache[p_str]
            active_lvl_idx = idx
            banner_text = (
                f"SWITCHED -> {entry['label']} ({entry['steps_label']} | "
                f"{entry['mean_reward']:.1f} rew | {entry.get('avg_kills', 0):.1f} kills)"
            )
            banner_until = time.time() + 2.0
            print(f"[levels] {banner_text}", flush=True)

        try:
            for ep in range(episodes):
                obs, _ = env.reset()
                ep_rew = 0.0
                step_idx = 0
                tic_idx = 0
                done = False
                last_info: dict[str, Any] = {}
                last_rgb = env.render()
                next_tic_at = time.perf_counter()
                lstm_states = None
                ep_start = np.ones((1,), dtype=bool)
                if recurrent:
                    action, lstm_states = model.predict(
                        obs, state=lstm_states, episode_start=ep_start, deterministic=False
                    )
                    ep_start = np.zeros((1,), dtype=bool)
                else:
                    action, _ = model.predict(obs, deterministic=False)
                feat_maps, action_probs = _inspect_ppo_step(model, obs, lstm_states, ep_start)

                while not done:
                    now = time.perf_counter()
                    if now >= next_tic_at:
                        # Query policy at exact trained decision cadence (every train_skip tics).
                        if tic_idx % train_skip == 0:
                            if recurrent:
                                action, lstm_states = model.predict(
                                    obs,
                                    state=lstm_states,
                                    episode_start=ep_start,
                                    deterministic=False,
                                )
                                ep_start = np.zeros((1,), dtype=bool)
                            else:
                                action, _ = model.predict(obs, deterministic=False)
                            feat_maps, action_probs = _inspect_ppo_step(
                                model, obs, lstm_states, ep_start
                            )
                            # Resolve opposing axes using stronger policy probability (MultiBinary only)
                            if (
                                not isinstance(env.action_space, gym.spaces.Discrete)
                                if "gym" in globals()
                                else np.asarray(action).ndim >= 1
                            ) and action_probs and len(action_probs) >= 6:
                                act_list = [int(v) for v in np.asarray(action).ravel()]
                                if len(act_list) >= 6:
                                    for a_i, b_i in ((0, 1), (2, 3), (4, 5)):
                                        if act_list[a_i] and act_list[b_i]:
                                            if action_probs[a_i] >= action_probs[b_i]:
                                                act_list[b_i] = 0
                                            else:
                                                act_list[a_i] = 0
                                    action = np.asarray(act_list, dtype=np.int8)
                            step_idx += 1
                        next_obs, r, terminated, truncated, info = env.step(action)
                        ep_rew += float(r)
                        last_info = info
                        last_rgb = env.render()
                        obs = next_obs
                        tic_idx += 1
                        next_tic_at = max(next_tic_at + tic_period, now - tic_period)
                        done = terminated or truncated

                    act_arr = np.asarray(action)
                    active_vis: Any = (
                        [i for i, v in enumerate(act_arr.ravel()) if int(v) != 0]
                        if act_arr.ndim >= 1 and act_arr.size > 1
                        else int(act_arr.item())
                    )
                    lvl_label = (
                        levels[active_lvl_idx]["label"]
                        if (levels and 0 <= active_lvl_idx < len(levels))
                        else ""
                    )
                    cnn_vis = obs["image"] if isinstance(obs, dict) and "image" in obs else obs
                    sig = viewer.render_frame(
                        frame_rgb=last_rgb,
                        active_action=active_vis,
                        stats={
                            "title": f"{cfg.name.upper()} {algo.upper()}",
                            "level_label": lvl_label,
                            "banner": banner_text if time.time() < banner_until else None,
                            "ep": ep + 1,
                            "episodes": episodes,
                            "step": step_idx,
                            "ep_reward": ep_rew,
                            "kills": last_info.get("kills", 0),
                            "hp": last_info.get("hp", 100),
                            "cells": last_info.get("cells", 0),
                        },
                        target_fps=display_hz,
                        cnn_obs=cnn_vis,
                        feat_maps=feat_maps,
                        action_probs=action_probs,
                    )
                    if sig is False:
                        break
                    if sig == "prev" and levels:
                        _switch_to(max(0, active_lvl_idx - 1))
                    elif sig == "next" and levels:
                        _switch_to(min(len(levels) - 1, active_lvl_idx + 1))
                    elif not isinstance(sig, bool) and isinstance(sig, int) and levels:
                        if 1 <= sig <= len(levels):
                            _switch_to(sig - 1)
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
