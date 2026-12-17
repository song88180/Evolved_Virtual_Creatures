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

[Creature Lab](simulator/) opens directly to a searchable list. Choose a
collection and select a creature, or use **Upload genotype JSON**. The browser
draws thumbnails from MuJoCo geometry as rows come into view. If preview
data is missing, the viewer loads the champion's starting pose separately
so playback continues uninterrupted. Each row shows the creature name,
saved fitness, task and controller. **Simulation task** changes playback
without changing the recorded score.

GitHub Pages includes the ten ranked champions in each of `top10_graph1` and
`top10_neural`. Playback uses **Swim to light** with four physics substeps.
The native server groups local runs by parent directory and uses the run
folder as the creature name. Runs with generation history also
have a checkpoint selector and a fitness plot.

To regenerate the catalog from these two folders under `runs/`, use
`conda run -n mujoco --no-capture-output python tools/export_web_runs.py`.
Review `docs/simulator/published-runs/` before publishing. The export includes
active genotypes, preview geometry, poses and ranking data. Keep the original runs, XML
and videos outside the site.

### Opponent presets

Contest tasks offer five opponent presets under `simulator/gallery/`.
Publishing the site shares these active genotypes with archived genes removed.

| Display name | File stem | Original run under `runs/` |
| --- | --- | --- |
| Ribbon | ray | `target_seeking/L1_graph_response025/s1` |
| Skipper | walker | `target_seeking/walk_stall_graph/s7` |
| Manta | star | `target_seeking/L1_graph_response025/s7` |
| Sprinter | racer | `neural_features/step/main/walking_x/neural_fast/seed4` |
| Grappler | cube | `cube_far` |
