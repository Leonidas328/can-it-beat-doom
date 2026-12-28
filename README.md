# can-it-beat-doom

> Forget *"Can it run Doom?"* — **can it BEAT Doom?**
>
> A pluggable RL & NEAT framework that watches, dies, retries, and evolves neural networks to conquer Doom live — with a MarI/O-style continuous dashboard.

## Watch It Evolve Live
```powershell
uv venv --python 3.11
uv pip install gymnasium numpy pillow pyyaml stable-baselines3 neat-python tensorboard vizdoom

.\.venv\Scripts\python.exe cli.py train --game doom --backend neat --generations 30 --watch
```

## Headless Training & Eval
```powershell
.\.venv\Scripts\python.exe cli.py list
.\.venv\Scripts\python.exe cli.py train --game doom --backend ppo --timesteps 100000
.\.venv\Scripts\python.exe cli.py eval  --game doom --backend ppo --episodes 5 --render
.\.venv\Scripts\python.exe cli.py train --game doom --backend neat --generations 30
.\.venv\Scripts\python.exe cli.py eval  --game doom --backend neat --episodes 5 --render
```

## Add Another Game
```powershell
.venv\Scripts\python.exe cli.py new-game my_game
```
Edit `games/my_game/adapter.py` (return a `gymnasium.Env` or subclass `core.screen_env.ScreenGameEnv`) and `games/my_game/config.yaml`, then run `train` / `eval`.
