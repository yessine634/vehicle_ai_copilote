# EV Copilot demonstration

Open `EV_Copilot_Demo.ipynb` from the repository root in VS Code or Jupyter and run its cells from top to bottom.

## Before the presentation

- Activate the project's Python environment and install the dependencies from the repository's `requirements.txt`.
- Configure `GROQ_API_KEY` in the project `.env` file. The notebook checks that the key exists but never prints it.
- Install SUMO and set `SUMO_HOME` so TraCI and sumolib can be imported.
- Ensure Valhalla and Open-Meteo are reachable. The notebook shows unavailable integrations as such.
- Ensure the local India energy-model artifact exists at `EV energy consumption/ev_energy_consumption_india_15_features.joblib`.
- Run from the repository root, since the notebook locates the project from its own path.

The notebook starts one SUMO-backed `TripSimulator` for the demonstration and closes it when the cleanup cell runs. Scenario questions use separate LangGraph thread IDs. The current graph uses an in-memory checkpointer: thread context lasts only for the current Python kernel and is lost after restarting it.

Live API calls and model inference require network access, credentials, and the model artifact. No successful responses or performance measurements are fabricated; failed or unavailable runs are reported in the notebook.
