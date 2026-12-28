# Tekken 8 Adapter (Offline Practice / VS CPU)

Uses `core.screen_env.ScreenGameEnv` to read the `TEKKEN 8` window pixels and send keyboard inputs. **For offline Practice / VS CPU use only.**

## Setup
1. Install screen-capture dependencies:
   ```powershell
   uv pip install mss opencv-python pydirectinput pygetwindow
   ```
2. Run Tekken 8 in **Borderless/Windowed** mode (e.g., 1280x720 or 1920x1080) and set your keyboard bindings to match `actions` in `config.yaml`:
   - `a`/`d`/`w`/`s` = movement
   - `u`/`i`/`j`/`k` = LP / RP / LK / RK
3. Verify `p1_hp_roi` and `p2_hp_roi` in `config.yaml` cover the top-left and top-right HP bars cleanly.
4. Train / evaluate from repo root:
   ```powershell
   .venv\Scripts\python.exe cli.py train --game tekken8 --backend ppo --timesteps 50000
   .venv\Scripts\python.exe cli.py eval  --game tekken8 --backend ppo --episodes 3
   ```
