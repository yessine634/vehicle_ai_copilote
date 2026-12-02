# Agentic AI Vehicle Copilot

An experimental, software-only electric-vehicle decision-support copilot. It combines a LangGraph agent with simulated vehicle telemetry, live route and weather services, and a machine-learning trip-energy estimate.

The project is under active development. The working end-to-end demonstration is a Jupyter notebook; `main.py` and `ui/app.py` are currently placeholders, not runnable application launchers.

## What it does

- **Vehicle monitoring:** reads simulated BMW i3 motion, battery, traffic, and estimated vehicle-health data from a SUMO traffic simulation.
- **Navigation:** resolves place names with OpenStreetMap/Nominatim and requests driving routes and road details from Valhalla.
- **Weather:** retrieves current conditions from Open-Meteo.
- **Trip-energy estimation:** runs a LangGraph subgraph that fetches fresh trip inputs and uses a saved scikit-learn model to estimate energy use and battery sufficiency.
- **Conversational tool use:** a Groq-hosted model selects tools through a LangGraph ReAct workflow. Conversation state is held in memory for the current notebook kernel.

These are decision-support estimates, not real vehicle telemetry or safety-critical advice. The EV and traffic are simulated, and the energy model was trained using an India EV dataset; its predictions may not generalize to other vehicles or regions.

## Project layout

| Path | Purpose |
| --- | --- |
| `agent/` | LangGraph workflow, prompts, state, and tool bindings |
| `tools/` | Weather, route, and vehicle-state integrations |
| `simulation/` | SUMO traffic/EV simulation and trip-energy estimation |
| `simulation/sumo/` | SUMO scenario configuration and network assets |
| `location/` | Place-name resolution |
| `EV energy consumption/` | Training data, notebook, and saved energy-model artifact |
| `demo/EV_Copilot_Demo.ipynb` | Interactive end-to-end copilot demonstration |
| `tests/` | Unit tests and opt-in live-service tests |
| `COMMANDS.txt` | Additional Windows commands and simulation options |

## Requirements

- Python with the packages listed in `requirements.txt`
- Eclipse SUMO installed and available on `PATH` (`sumo`; `sumo-gui` for graphical runs)
- Network access for Groq, Open-Meteo, Valhalla, and OpenStreetMap/Nominatim features
- A Groq API key to run the language-model copilot
- The saved model file `EV energy consumption/ev_energy_consumption_india_15_features.joblib` for energy estimates

The model file is present in the development workspace, but `.joblib` files are ignored by Git. A fresh clone therefore needs to obtain this artifact separately from the project maintainers before using trip-energy estimation.

## Set up on Windows

Run these commands in PowerShell from the repository root.

1. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use the project's existing Conda environment instead, or follow your organization's PowerShell policy.

2. Install the Python dependencies:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   The Jupyter launcher is not in `requirements.txt`. To run the demo notebook, install it in the same environment:

   ```powershell
   python -m pip install jupyter
   ```

3. Install SUMO, then open a new terminal so its environment changes take effect. Confirm that `SUMO_HOME` is set and that SUMO is on `PATH`:

   ```powershell
   $env:SUMO_HOME
   sumo --version
   ```

   If the installer did not configure the current terminal, set the paths for this session, adjusting the installation folder if needed:

   ```powershell
   $env:SUMO_HOME = "C:\Program Files (x86)\Eclipse\Sumo"
   $env:Path += ";$env:SUMO_HOME\bin"
   ```

   Check the Python/SUMO integration:

   ```powershell
   python tests\test_sumo_install.py
   ```

4. Create a local `.env` file and add your Groq key:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

   Set `GROQ_API_KEY` in `.env`. Keep this file private; it is excluded from Git. The current route integration uses public Valhalla and OpenStreetMap/Nominatim endpoints and does not read `ROUTING_API_KEY`.

## Run the demonstration

With the virtual environment active and SUMO configured, start Jupyter from the repository root:

```powershell
jupyter notebook demo\EV_Copilot_Demo.ipynb
```

Alternatively, open `demo/EV_Copilot_Demo.ipynb` in VS Code, select the same Python environment as its kernel, and run the cells from top to bottom. The notebook starts a SUMO-backed trip, initializes the copilot when the required services and credentials are available, and demonstrates vehicle monitoring, routing, and trip-energy estimation. It reports unavailable integrations rather than fabricating results.

The graph uses an in-memory checkpointer: conversation threads last only for the current notebook kernel and are lost when the kernel is restarted.

## Run SUMO simulations directly

Run the Sfax BMW i3 simulation in the terminal:

```powershell
python -m simulation.sumo_sfax
```

Open the Sfax scenario in SUMO-GUI:

```powershell
$env:RUN_SUMO_GUI_DEMO = "1"
python -m simulation.sumo_sfax
Remove-Item Env:RUN_SUMO_GUI_DEMO
```

Choose a Sfax traffic level (`low`, `normal`, or `heavy`) and optionally change the initial battery charge or ambient temperature:

```powershell
$env:SUMO_TRAFFIC_LEVEL = "heavy"
$env:SUMO_INITIAL_SOC_PERCENT = "70"
$env:SUMO_AMBIENT_TEMPERATURE_C = "30"
python -m simulation.sumo_sfax
Remove-Item Env:SUMO_TRAFFIC_LEVEL, Env:SUMO_INITIAL_SOC_PERCENT, Env:SUMO_AMBIENT_TEMPERATURE_C
```

Run the Route El Ain to ENET'Com scenario:

```powershell
python -m simulation.sumo_enetcom
```

Set `RUN_SUMO_GUI_DEMO` to `"1"` before that command to show the graphical simulation. More configuration examples are in [`COMMANDS.txt`](COMMANDS.txt).

## Run tests

Run the regular test suite from the repository root:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Live-service tests are opt-in and may require internet access, `.env` credentials, and/or a working SUMO installation. For example, to run the live weather test:

```powershell
$env:RUN_LIVE_WEATHER_TEST = "1"
python -m unittest tests.test_weather -v
Remove-Item Env:RUN_LIVE_WEATHER_TEST
```

The other opt-in flags and individual test commands are documented in [`COMMANDS.txt`](COMMANDS.txt).

## Current limitations

- `python main.py` and `streamlit run ui\app.py` do not start an application yet.
- Route and weather results depend on public external services and their data quality/availability.
- SUMO telemetry is simulated; the supplementary EV-health values are estimates.
- The energy model uses proxy assumptions for some vehicle and trip inputs. Missing route grade and acceleration use configured defaults, and the India-trained model may not represent a BMW i3 or Tunisian driving conditions accurately.
- The saved energy-model artifact is not included in Git, so energy estimation requires obtaining it separately.
