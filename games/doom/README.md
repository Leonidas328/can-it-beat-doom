# Doom Adapter (ViZDoom)

Uses ViZDoom's built-in Gymnasium scenarios (`VizdoomBasic-v1`, `VizdoomDeadlyCorridor-v1`, `VizdoomDefendCenter-v1`, etc.) with a lightweight grayscale screen wrapper.

## Commands
```powershell
.venv\Scripts\python.exe cli.py train --game doom --backend ppo --timesteps 50000
.venv\Scripts\python.exe cli.py eval  --game doom --backend ppo --episodes 5 --render
.venv\Scripts\python.exe cli.py train --game doom --backend neat --generations 20
.venv\Scripts\python.exe cli.py eval  --game doom --backend neat --episodes 5 --render
```

Change `scenario:` in `config.yaml` to train separate models for different Doom scenarios.
