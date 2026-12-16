# Evol Virtual Creature Documentation Site

This directory contains a static GitHub Pages documentation site.

To publish it:

1. Push the repository to GitHub.
2. Open the repository settings.
3. Go to **Pages**.
4. Choose **Deploy from a branch**.
5. Select the branch and the `/docs` folder.
6. Save the settings.

GitHub will serve `docs/index.html` as the project documentation page.


## Editing the Documentation

- `index.html`: main user-facing guide and concept overview.
- `api-reference.json`: structured API content rendered by `api.html`.
- `api.html`: static renderer for the API JSON. Use `api.html?module=evc3d.genes` to link directly to one module.
- `styles.css`: documentation site styling.

## Creature Lab

The static entry point is `simulator/index.html`. Preview the site from the
repository root with `conda run -n mujoco --no-capture-output python -m http.server 8000 --bind 127.0.0.1 --directory docs`
and visit `http://localhost:8000/simulator/`. Publishing the existing
`docs/` directory also publishes this subdirectory.

After changing simulation code, rebuild the deterministic source archive
with `conda run -n mujoco --no-capture-output python tools/build_web_runtime.py`.
Review the archive before publishing. It contains the working tree's simulation
sources, including any local changes. The worker loads Pyodide 0.29.3, NumPy
and MuJoCo 3.10.0 from jsDelivr, unpacks the archive, and uses `bridge.py`
to adapt MuJoCo's JavaScript arrays to the Python scene API. The native
server uses the same frontend and imports the Python package directly.
The renderer uses Three.js 0.180.0 and OrbitControls. The upstream files
and MIT license are under `simulator/vendor/`.

### Published runs

On GitHub Pages, [Runs](simulator/#runs) shows the ten ranked champions in
each of `top10_graph1` and `top10_neural`. Select a collection and a rank
to load that swimmer. Fitness and target reach rates come from the saved
evaluations. These collections contain no generation history or run config.
Playback uses the **Swim to light** defaults with four physics substeps.
The native server keeps its own Runs browser for local experiments.

To regenerate the catalog from these two folders under `runs/`, use
`conda run -n mujoco --no-capture-output python tools/export_web_runs.py`.
Review `docs/simulator/published-runs/` before publishing. The export includes
only active genotypes and the ranking data. Keep the original runs, XML
and videos outside the site.

### Gallery

The gallery uses copies of five local champions with archived genes removed.
The thumbnails are rendered from their actual MuJoCo geometry. Publishing
the gallery shares these active genotypes.

| Display name | File stem | Original run under `runs/` |
| --- | --- | --- |
| Ribbon | ray | `target_seeking/L1_graph_response025/s1` |
| Skipper | walker | `target_seeking/walk_stall_graph/s7` |
| Manta | star | `target_seeking/L1_graph_response025/s7` |
| Sprinter | racer | `neural_features/step/main/walking_x/neural_fast/seed4` |
| Grappler | cube | `cube_far` |
