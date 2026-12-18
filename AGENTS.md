# Project Instructions

When running Python scripts, tests, or checks for this project, always use the conda environment named `mujoco`.

Use:

```bash
conda run -n mujoco --no-capture-output python -m pytest
```


# Project File Map

Use this map to choose files before broad searches:

- `evc3d/genes.py`: core gene dataclasses and low-level validation. Edit for new `NodeGene` or `ConnectionGene` fields, attachment-face rules, symmetry rules, orientation math, part types (`body`/`eye`; eyes are rigidly attached leaf spheres of fixed radius `EYE_RADIUS`, 0.01 m, and never the root), or constructor validation.
- `evc3d/genotype.py`: top-level `Genotype` container. Edit when active or archived genetic material fields change.
- `evc3d/genotype_io.py`: JSON schema loading, old-genotype migration, and serialization. Edit when genotype JSON fields, defaults, or backward compatibility behavior changes.
- `evc3d/mutation/`: genotype mutation, one mixin per subsystem, combined into `GenotypeMutationMixin` (inherited by `Genotype`; `genotype.mutation()` is the entry point). `selection.py` chooses what to mutate (eye evolution is gated by `allow_eye_mutation`, which adds no random draws when off); `values.py` mutates one field (per-field specs, repairs); `neural.py` neural weights (including the growable `neural_eye_w1` eye weights); `brain.py` graph brain mutation (weights, sources, functions, neuron growth, seeding, garbage collection); `topology.py` connection/node operators and fresh genes; `mesh.py` mesh gene operators and shape changes to and from the run's one mesh shape (`mesh_shape`, adds no random draws when None); `gene_pool.py` naming, archiving, pruning; `settings.py` constants, including `CONNECTION_MUTABLE_FIELDS` (the single ordered list of mutable connection fields; keep its order, random choices index into it).
- `evc3d/phenotype.py`: genotype-to-MJCF expansion. Edit when body placement, joints, motors, symmetry reflection, body quaternions, geometry, collision settings, or task-specific XML output changes.
- `evc3d/mesh.py`: mesh body-part geometry (numpy only, MuJoCo-free): vertices and faces of the three mesh shapes (`radial_mesh`, `hull_mesh`, `superquadric`) inside the unit cube, surface projection for child attachment, mirroring, and primitive-to-mesh conversion. Mesh constants and the mesh gene dataclasses (`RadialMeshGene`, `HullMeshGene`, `SuperquadricGene`) live in `genes.py`, which imports this module only when a mesh needs it, so plain genotypes never load numpy.
- `evc3d/light.py`: light sensing math (MuJoCo-free): the three signals an eye reads from the `light_source` site (intensity, azimuth, elevation in the eye's frame) and the mirrored-eye rule. Edit to change what eyes sense.
- `evc3d/brain_functions.py`: the graph brain's 23 neuron functions (`evaluate_neuron`) and their state. Edit to add or change a neuron function.
- `evc3d/brain_genes.py`: graph brain genes (`BrainNeuron`, `BrainInput`, `BrainEffector`, `BrainGene`) and source-string parsing. Edit for source syntax or brain gene fields.
- `evc3d/brain_compile.py`: flattens a genotype's nested brain over the generated body parts into a `BrainSpec`. Edit for how sources resolve across parts.
- `evc3d/controller_spec.py`: MuJoCo-free controller sizes, the `ActuatorController` record, neural-weight helpers, `NeuralSpec` (optional neural inputs and hidden size), and the compiled `BrainSpec`. Genotype modules import this, never `control.py`, so genotype loading does not need MuJoCo.
- `evc3d/control.py`: applies controllers to a running simulation (`apply_controller`, actuator ID lookup, `BrainRuntime` for graph mode, `EyeReader` for neural eye inputs). Edit for per-step sine, neural, or graph control and brain sensors.
- `evc3d/graph_analysis.py`: graph validity and generated body-count and eye-count analysis. Edit for recursion, terminal-only, missing-node, or max-body-count validation rules.
- `evc3d/evaluation.py`: scoring (`evaluate_task`): scoring rules (volume limits, start rules, collision disqualification) and the metric rollout (`_run_episode`, with `_FloorContactTracker` and `_UprightTracker`). The engine reports every metric it can measure and holds no task-specific scoring terms; those live in the task modules. Edit for metrics or scoring rules.
- `evc3d/simulation.py`: mechanics shared by scoring and viewing (`start_episode` placement and settling, state copy, floor/height geometry, instability and self-collision checks). Edit for anything evaluation, the viewer, and MP4 recording must do identically.
- `evc3d/evolution_tasks/__init__.py`: task registry (`task_definition`, `task_names`, `load_task_definition`); task modules live alongside. Each task is one module, `evolution_tasks/<task>.py`: its config fields, environment, and fitness function. Helper modules (listed in `NON_TASK_MODULES`, never loaded as tasks): `contests.py` (what the head-to-head contest tasks share: `ContestConfig` fields, Sims's `relative_score`, result fields), `config.py` (`EnvironmentFamily`, `EvaluationConfig`, CLI option-name tuples, default constants), `shared.py` (`TaskDefinition`, `RolloutPolicy`, result bases, `make_result`, `failed_result`, registry state), `families.py` (environments, config and result bases, and flying score terms shared by the `_x`/`_away` task pairs), and `targets.py` (what the light-seeking tasks share: `TargetConfig` fields, target layout, light placement, stillness penalty, result fields). `walking_cube.py` is the head-to-head contest task (`RolloutPolicy.contest`): two walkers compete for a cube (Sims 1994), scored by `evc3d/match.py` and `evc3d/competition.py`, not by `evaluate_task`. `swimming_target.py` and `walking_target.py` are the light-seeking tasks: targets in opposite pairs (3D for swimming, a horizontal ring placed after settling for walking), one episode per target (`RolloutPolicy.track_target`), and eye evolution on by default (`TaskDefinition.allow_eye_evolution`).
- `evc3d/match.py`: one head-to-head match (contest tasks): `build_match` puts two creatures (builders with name prefixes `a_`/`b_`) and a cube into one MuJoCo model; `Match` places (opposite sides, second turned 180 degrees), relaxes each creature far away, slides it in to `start_gap` at rest, and runs it and measures both creatures; `evaluate_match` scores both with the task's fitness callback. Collision bits (`contest_collision_bits`) are why the second creature has its own type bit. Edit for contest scene, placement, collision, or per-match metrics.
- `evc3d/competition.py`: scores a whole population of a contest task by matches (`pairing_rounds`, `evaluate_contest`): each creature plays `config.opponents` matches against others of its generation and its fitness is the mean. Edit for pairing patterns or how match results combine.
- `evc3d/evolution.py`: population helpers (evaluate a population, elite/tournament selection, mutation of children, generation summaries). Edit for selection, population initialization, or mutation scheduling.
- `evc3d/map_elites.py`: MAP-Elites quality-diversity evolution (`evc3d evolve --algorithm map-elites`): descriptor axes over numeric result fields (`descriptor_axes`, defaults `body_count` x `total_volume`), the `Archive` grid (fittest creature per cell, coverage, QD-score), `next_batch` breeding from uniformly drawn archive parents, and `verify_candidates` (finer-physics re-scoring of archive entrants). Contest tasks are not supported. Edit for archive rules, descriptors, or MAP-Elites breeding.
- `evc3d/run_artifacts.py`: files written into an evolve run directory (config, best genotypes, metrics, best XML, generation checkpoints, the MAP-Elites `archive/`). Edit for run output layout.
- `evc3d/scene.py`: shared display setup for viewer and video (build for a task, placement and settling without scoring rules, lighting, floor, one controlled step with failure checks). Edit for anything both display modes should share.
- `evc3d/video.py`: MP4 recording loop (`evc3d view --mp4`). Edit for frame capture, video camera motion, or shadow tweaks.
- `evc3d/viewer.py`: interactive MuJoCo window loop (`evc3d view`). Edit for live stepping, pacing, or viewer camera.
- `evc3d/cli/__init__.py`: the `evc3d` command entry point (`evc3d <command>`, also `python -m evc3d`); subcommand registration, parsing, and usage-error handling.
- `evc3d/cli/args.py`: option groups shared by subcommands (genotype, environment, scoring, mutation). Environment and scoring values are validated by `EnvironmentFamily` and `EvaluationConfig` themselves (`evolution_tasks/config.py`); `validate_task_options` rewords their errors with option names. When adding a task option, add it here, name the option after its config field and add the field to `CONFIG_FIELD_OPTIONS` (or `ENVIRONMENT_FIELD_OPTIONS`) in `config.py`, and put any value rule in the config's `__post_init__`.
- `evc3d/cli/evolve.py`: `evc3d evolve`, population-based evolution and run artifacts; `--algorithm ga` (default) or `map-elites` (`_run_map_elites`).
- `evc3d/cli/run_header.py`: the settings summary `evc3d evolve` prints at start and saves as `run_info.txt`.
- `evc3d/cli/evaluate.py`: `evc3d evaluate`, scoring one genotype and printing metrics.
- `evc3d/cli/mutate.py`: `evc3d mutate`, writing a randomly mutated copy of a genotype.
- `evc3d/cli/build.py`: `evc3d build`, writing the MuJoCo XML scene for a genotype.
- `evc3d/cli/view.py`: `evc3d view`, watching a genotype in an interactive window or recording it with `--mp4`.
- `pyproject.toml`: package metadata and the `evc3d` console script (`pip install -e .`).
- `examples/*.json`: seed genotype recipes used by CLIs and tests; `swimmer_eye_neural.json` and `swimmer_eye_graph.json` are the one-eyed seeds for `swimming_target`; `walking_target` uses `swimmer_eye_neural.json` and `walker_eye_graph.json` (the graph seed with half-strength legs, since the graph seed collapses under gravity); `mesh_radial.json`, `mesh_hull.json` and `mesh_superquadric.json` are the example creature with every part a mesh.
- Tests mirror the package: `tests/test_<module>.py` tests `evc3d/<module>.py`. `test_cli.py` covers all `evc3d` subcommands' parsing and behaviour; `test_view.py` covers `evc3d view`, `viewer.py`, and `scene.py`; `test_evaluation.py` covers `evaluation.py` and the task modules; `test_match.py` covers `match.py`, the contest helpers and the `walking_cube` fitness; `test_competition.py` covers `competition.py` and contest scoring in `evolution.py`; `test_genotype_mutation.py` covers `evc3d/mutation/`; `test_symmetry.py` covers symmetry across genes, I/O, and phenotype; `test_brain.py` covers the graph brain (functions, genes, compile, runtime, mutation, I/O); `test_light.py` covers `light.py` and eyes sensing a light source end to end (phenotype eyes, `EyeReader`, neural eye weights, graph light sensors, mirrored eyes); `test_mesh.py` covers `mesh.py` and mesh body parts end to end (genes, JSON, phenotype surface attachment and mirroring, hull volume, `mutation/mesh.py`); `test_map_elites.py` covers `map_elites.py` and `run_artifacts.save_archive` (the CLI path is in `test_cli.py`).
- `tests/helpers.py`: shared test helpers (`tree_node`/`tree_genotype` for inline genotypes, `make_definition` for private task-definition copies, `make_creature`, `placed_walker`). Never modify `task_definition(...)` results in tests; they are shared registry objects.
- `tests/test_api_reference.py`: checks `docs/api-reference.json` against the code (names exist, parameters and defaults match, public members documented).
- `docs/`: static GitHub Pages documentation site. Update `docs/index.html` for user-facing concepts and `docs/api-reference.json` for the API reference. The API reference is hand-written but checked by `tests/test_api_reference.py`: after changing a public signature, default, class, or module, update its entry until that test passes.
- `CODE_EXPLANATION.md`: narrative architecture walkthrough for humans and agents.

# Codex Git Workflow

When modifying tracked files in this project:

1. Before editing, inspect `git status` and avoid overwriting user changes.
2. After editing, do not commit automatically.
3. Unless the user already chose, end the response with a proposed `git commit -m` message. Ask whether to (1) commit here, (2) keep changes uncommitted, (3) commit in a new worktree on a new branch, or (4) revert Codex's changes.
4. Treat a request to commit to a new branch as option 3.
   - Use `git worktree add -b <branch> <path> <base>`. Default to a fresh sibling directory and the current `HEAD`. Leave the original checkout on its branch.
   - If requested up front, work in the new worktree from the start. If edits already exist, copy only the approved changes, including relevant new files.
   - After verifying the new commit contains the approved changes, remove only those changes from the original checkout and its index. Preserve unrelated edits, their staging, and any later changes. If verification fails, leave the originals intact. If any edits cannot be separated safely, leave them in place and explain why.
   - After committing, report the worktree path, branch, commit hash, and any edits left in the original checkout.
5. For either approved commit option, run `git add` in the chosen worktree and verify the staged diff includes only the approved changes. Run relevant checks and `git commit -m "<proposed message>"`.
6. For option 2, leave the working tree as-is. For option 4, revert only Codex's changes from this task. Preserve unrelated user changes.
7. Never push unless the user explicitly asks.
