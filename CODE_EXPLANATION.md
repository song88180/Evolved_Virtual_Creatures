# Python Code Explanation

This project turns a small graph-like genotype into a MuJoCo creature model. The runnable entrypoint is the `evc3d` command (`evc3d/cli/`), with subcommands to evolve, evaluate, mutate, build, and view creatures. For example, `evc3d mutate` applies random mutations to a genotype and `evc3d build` writes the generated MJCF XML to `generated_creature.xml`:

```bash
conda run -n mujoco --no-capture-output evc3d mutate --output mutated.json --mutations 3 --seed 42
conda run -n mujoco --no-capture-output evc3d build --genotype mutated.json
```

## Main Idea

The code separates a creature into two conceptual layers:

1. **Genotype**: a compact description of body-part types and how they connect.
2. **Phenotype**: the expanded MuJoCo XML model produced from that genotype.

This mirrors evolutionary robotics terminology. The genotype is the recipe, and the phenotype is the actual simulated body generated from that recipe.

## Module Layout

The code is split by responsibility:

- `evc3d/cli/`: the `evc3d` command. `args.py` defines the option groups shared by subcommands (genotype, environment, scoring, mutation); `evolve.py`, `evaluate.py`, `mutate.py`, `build.py`, and `view.py` each define one subcommand. `evc3d/__main__.py` enables `python -m evc3d`.
- `evc3d/genes.py`: `NodeGene` and `ConnectionGene` dataclasses plus validation helpers for attachment faces, symmetry, and orientation.
- `evc3d/genotype.py`: top-level `Genotype` dataclass that combines active genes, archived genes, and mutation behavior.
- `evc3d/genotype_io.py`: JSON genotype loading, old-schema migration, and serialization.
- `evc3d/mutation/`: in-place mutation operators, split by subsystem (choosing targets, field values, neural weights, graph brain, topology, gene bookkeeping) and combined into the `GenotypeMutationMixin` that `Genotype` inherits.
- `evc3d/controller_spec.py`: controller sizes, the `ActuatorController` record, neural-weight helpers, and the compiled `BrainSpec`, with no MuJoCo dependency, so genotype code can run without the simulator.
- `evc3d/brain_functions.py`, `evc3d/brain_genes.py`, `evc3d/brain_compile.py`: the graph brain's 23 neuron functions, its genes (neurons, effectors, source strings), and the compiler that flattens a genotype's nested brain into a `BrainSpec`.
- `evc3d/mesh.py`: mesh body-part geometry (numpy only, no MuJoCo): the three mesh kinds' vertices and faces, surface projection for attachments, and primitive-to-mesh conversion (see "Mesh Body Parts").
- `evc3d/light.py`: light sensing math, with no MuJoCo dependency: the three signals an eye part reads from the task's light source.
- `evc3d/control.py`: applies sine, neural, or graph controllers to a running MuJoCo simulation each step (`BrainRuntime` runs the graph brain; `EyeReader` feeds eyes to neural networks).
- `evc3d/match.py`: one head-to-head match for contest tasks: two creatures and a cube in one MuJoCo model, placed, settled, run and measured (see "The Cube Contest").
- `evc3d/competition.py`: scores a population of a contest task by matches between its creatures.
- `evc3d/evolution.py`: population helpers for evolution: evaluate a population, select elites and tournament winners, mutate children, and summarize generations.
- `evc3d/map_elites.py`: MAP-Elites, the quality-diversity alternative to the generational GA (see "Quality-Diversity: MAP-Elites").
- `evc3d/run_artifacts.py`: the files `evc3d evolve` writes into a run directory (including `run_info.txt`, the settings summary built by `evc3d/cli/run_header.py`).
- `evc3d/graph_analysis.py`: graph validation and node-count checks, plus `count_eye_instances` (how many eyes the phenotype will have).
- `evc3d/phenotype.py`: MJCF phenotype generation, including body quaternions and rotated attachment placement.
- `evc3d/evaluation.py`: scoring: `evaluate_task`, the scoring rules (volume limits, start rules, collision disqualification), and the metric rollout.
- `evc3d/simulation.py`: mechanics shared by scoring and viewing: episode start (placement, settling), state copy, floor and height geometry, and the instability and self-collision checks.
- `evc3d/evolution_tasks/`: the task registry (`task_definition`, `task_names`) in `__init__.py`, plus one module per task (config fields, environment, result type, fitness callback, and `TASK_DEFINITION`). `config.py` owns `EnvironmentFamily` and `EvaluationConfig`; `shared.py` owns the task metadata types (`TaskDefinition`, `RolloutPolicy`, result bases), `make_result`, the generic `failed_result`, and registry state; `families.py` holds what the paired `_x`/`_away` tasks share (environments, config and result bases, flying score terms).
- `evc3d/scene.py`: shared display setup: builds a creature for a task, places and settles it like the scored rollout (without enforcing scoring rules such as start rules or volume limits), tunes lighting and floor, and steps the controlled simulation with evaluation's failure checks.
- `evc3d/video.py`: MP4 recording on top of `scene.py` (`evc3d view --mp4`).
- `evc3d/viewer.py`: interactive MuJoCo window on top of `scene.py` (`evc3d view`), running until closed.

## Genotype Data Structures

The genotype section defines three dataclasses: `ConnectionGene`, `NodeGene`, and `Genotype`. This walkthrough explains what their fields mean; exact types and default values are in the API reference (`docs/api-reference.json`, rendered on the documentation site), which a test keeps in sync with the code.

### `ConnectionGene`

A `ConnectionGene` describes how one body-part node connects to another. Its important fields are:

- `name`: the globally unique connection-gene identifier.
- `child`: the name of the child node to attach.
- `parent_face`: the parent box face where the child joint is attached.
- `surface_uv`: normalized coordinates from `-1` to `1` along the two remaining axes in X/Y/Z order.
- `orientation`: child body Euler orientation in degrees relative to the parent body.
- `symmetry`: any subset of `"xy"`, `"xz"`, and `"yz"`; every selected plane doubles the child subtree.
- `axis`: the translation axis for slide joints, rotation axis for hinge joints, or motor torque axis for ball joints.
- `scale`: geometric scale applied by connection hierarchy order: `node.size * scale ** (order - 1)`. Symmetry siblings created from the same parent share an order.
- `terminal_only`: adds the child only on the terminal occurrence of the parent node. A terminal-only connection cannot point back to its own node.
- `motor_enabled`: whether the articulated joint on this connection gets a motor.
- `motor_gear` and `ctrlrange`: MuJoCo actuator settings for the generated motor.
- `control_amp`, `control_freq`, `control_phase`, `control_phase_depth_scale`, and `control_phase_order_scale`: open-loop sine controller parameters. `control_freq` is a dimensionless multiplier (mutation snaps it to the harmonics 0.5, 1, 2, 3, 4) applied to the genotype's `global_control_freq`, a base angular frequency in rad/s. The joint's sine angular frequency is their product in rad/s; divide by 2π for cycles per second.
- `neural_w1`, `neural_b1`, `neural_w2`, and `neural_b2`: the two-layer neural controller tensors for this connection.
- `neural_output_axes`: signed physical axes associated with the neural output rows, allowing joint-type mutations to preserve an output's direction.
- `neural_eye_w1`: first-layer weights for the creature's eyes (3 columns per eye, in build order). They start empty, so a network ignores eyes until mutation grows weights for them; see [Eyes and Light](#eyes-and-light).

New neural connections receive Gaussian-random tensors. Joint-type mutation preserves compatible tensors, expands one-output hinge/slide networks when they become three-output ball networks, and keeps one randomly selected directional output when a ball network becomes hinge or slide. Fixed joints retain their tensors unchanged but exclude them from mutation until they become articulated again.

The connection orientation is constrained: after applying the Euler rotation, the child body's local `+X` axis must point within 90 degrees of the selected parent face normal. This prevents children from being genetically oriented back into or sideways across the parent attachment surface. The `phase_for()` helper combines the base phase with depth-based and actuator-order-based offsets. This lets repeated segments move with a wave-like timing pattern while still using one compact connection recipe. Mirrored copies reuse the same logical actuator order, amplitude, harmonic frequency multiplier, and phase. Their hinge axes and body orientations are reflected so equal controls produce mirror-symmetric motion.

With all three symmetry planes selected, one connection generates `2 ** 3 = 8` mirrored child subtrees. Copies are retained even when an attachment lies directly on a symmetry plane.

### `NodeGene`

A `NodeGene` describes one reusable body-part type. It includes:

- `name`: a symbolic name such as `"body"`, `"segment"`, or `"limb"`.
- `size`: local bounding half extents for this body part.
- `shape`: body geometry shape: `"box"`, `"ellipsoid"`, `"capsule"`, or `"cylinder"`. Capsules and cylinders use local X as the main axis and normalize Y/Z to the same circular radius. A part may also be a mesh: `"radial_mesh"`, `"hull_mesh"`, or `"superquadric"` (see "Mesh Body Parts").
- `mesh`: mesh shapes only: the mesh gene (`RadialMeshGene`, `HullMeshGene`, or `SuperquadricGene`).
- `joint_type`: `"free"` for the root body, or `"hinge"`, `"slide"`, or `"ball"` for articulated parts.
- `recursive_limit`: how many times this node type can appear along one recursive path.
- `child_connections`: ordered names resolved through `Genotype.connections`.
- `orientation`: Euler orientation in degrees. Only the root node's orientation is used as the generated root body's world-relative initial orientation.
- `part`: `"body"` (default) or `"eye"`. Eyes sense light. For now an eye must have shape `"sphere"` (a shape only eyes may use), and every eye has the fixed radius `EYE_RADIUS` (0.01 m): its size is set to that whatever the gene says, never mutates, and is not scaled by a connection's `scale`. An eye also attaches rigidly (`joint_type` `"fixed"`, which never mutates), is a leaf (no child connections), and the root is never an eye: a 2 g sphere with its own joint gets huge drag accelerations and makes the simulation numerically unstable. Mutation respects this: only a leaf that is not the root can become an eye, and eyes are never chosen as the origin of a new connection.

Different nodes may reference the same connection name, intentionally sharing one mutable connection gene. A node may not repeat a name in its own list.

### `Genotype`

`Genotype` wraps the full creature recipe. `root` names the starting node, while `nodes` and `connections` are name-keyed active gene maps. Archived genes use the same map shape. `control_mode` selects the global controller family for the whole simulation: `"neural"`, `"sine"`, or `"graph"`.

### Genotype Mutation

`Genotype.mutation()` randomly changes mutable genotype parameters in place before the phenotype is built. It supports two modes:

- `num_mutations`: choose a fixed number of distinct mutable parameters uniformly at random.
- `mutation_rate`: independently mutate each mutable parameter with the given probability.

Mutable parameters include node fields such as `size`, `shape`, `joint_type`, `recursive_limit`, and `orientation`, plus connection fields such as `parent_face`, `surface_uv`, `orientation`, `symmetry`, `axis`, `motor_enabled`, `motor_gear`, `ctrlrange`, and the controller values. The genotype-level `control_mode` is not mutable during evolution. Orientation components mutate with normal angular noise and are wrapped into `[-180, 180]` degrees. If a connection `parent_face` or `orientation` mutation violates the child-normal constraint, the connection is repaired to a face-aligned orientation. Slide joints are disabled for random mutation by default; use `--allow-slide-joint` on mutation entrypoints to let mutations create them. Eye evolution (turning parts into eyes and back, and fresh eyes) is gated by `allow_eye_mutation`: each task sets the default (`TaskDefinition.allow_eye_evolution`, on only for `swimming_target`) and `--eye-evolution`/`--no-eye-evolution` override it. `--eyes-on-root-only` (`eyes_on_root_only`) additionally keeps new eyes on the root node gene: a leaf becomes an eye, and a fresh eye appears, only when every connection reaching it leaves the root, and connection moves that would put an eye under another node are skipped; eyes already elsewhere stay. When it is off, mutation makes no extra random draws, so existing seeded runs reproduce exactly; eyes already in a genotype stay (their shape never mutates, and their size mutates as one radius).

The method prints the mutation details as it applies them:

```text
Applying 2 genotype mutation(s):
  - connection 'segment' -> 'limb' #1.control_phase_order_scale: 0.0 -> -0.1330023623471946
  - connection 'segment' -> 'segment' #0.motor_gear: 2.0 -> 2.0837977275654938
```

For tuple or list fields, the output names the mutated element and also shows the final full field value:

```text
connection 'segment' -> 'segment' #0.surface_uv[0]: 0.0 -> 0.05 (final surface_uv: (0.05, 0.0))
```

Positive numeric fields are nudged by a small relative amount and clamped above zero. Boolean fields are flipped. Relative fields, such as surface coordinates, axes, phases, and control ranges, receive a random additive perturbation.

## Example Genotype

The `examples/example_genotype.json` file stores a simple creature recipe:

```text
body -> segment -> segment -> ... -> segment
              |          |              |
            limbs      limbs          limbs
```

JSON arrays are used for vector values such as `size`, `surface_uv`, `axis`, and `orientation`. Node `shape` defaults to `"box"` when omitted. Existing JSON files without `orientation` still load: missing root orientations default to identity, and missing connection orientations default to identity for `+x` attachments or to a compatible face-aligned orientation for non-`+x` attachments migrated from older schemas.

The file defines three node types:

- `body`: the root body, using a free joint so the whole creature can move in space.
- `segment`: a repeated hinge-connected body segment.
- `limb`: a side limb attached to each generated segment.

The key recursive detail is this connection:

```json
{
  "child": "segment",
  "axis": [0, 1, 0],
  "parent_face": "-x",
  "surface_uv": [0.0, 0.0],
  "orientation": [0.0, 0.0, 180.0]
}
```

Because `segment` connects to another `segment`, the genotype can expand into a chain. The `recursive_limit=10` on the `segment` node prevents that self-connection from expanding forever, producing up to ten segment bodies along that branch.

Each segment creates a limb at positive Y and mirrors its full subtree across the XZ plane to create the negative-Y limb:

```python
genotype.connections["segment_to_limb"] = ConnectionGene(
    name="segment_to_limb", child="limb", axis=(1, 0, 0),
    parent_face="+y", orientation=(0.0, 0.0, 90.0), symmetry=("xz",),
)
segment.child_connections.append("segment_to_limb")
```

## `PhenotypeBuilder`

`PhenotypeBuilder` is responsible for converting the genotype into MJCF XML.

```python
class PhenotypeBuilder:
    def __init__(self, genotype: Genotype):
        self.genotype = genotype
        self.body_counter = 0
        self.joint_counter = 0
        self.motor_counter = 0
        self.actuator_xml = None
```

The counters ensure that generated bodies, joints, and motors get unique names. This matters because MuJoCo expects named elements to be unique. `actuator_xml` stores the generated `<actuator>` element so recursive body-generation calls can add motors to the same actuator section.

### Name Helpers

The methods `new_body_name()`, `new_joint_name()`, and `new_motor_name()` increment counters and return names such as:

- `segment_2`
- `segment_joint_3`
- `segment_joint_3_motor_2`

These names make the generated XML easier to inspect and avoid collisions when the same genotype node is expanded many times.

## Building the MuJoCo XML

The `build()` method creates the top-level MJCF model:

```python
mujoco_xml = ET.Element("mujoco", model="genotype_creature")
```

It then adds standard MuJoCo sections:

- `<compiler>`: sets angles to degrees.
- `<option>`: sets simulation options. `swimming_x` and `swimming_away` use zero gravity with water-like fluid density and viscosity, `walking_x` and `walking_away` use Earth gravity without fluid drag, and `flying_x` and `flying_away` use Earth gravity with air-like MuJoCo fluid density, viscosity, and geom fluid coefficients.
- `<default>`: defines default geometry, joint, and motor properties.
- `<worldbody>`: contains the floor, light, and creature bodies.
- `<actuator>`: contains motors for motor-enabled hinge, slide, and ball joints.

The default geometry settings make body parts box-shaped, moderately dense, and frictional. Swimming tasks disable floor contacts unless self-collision is enabled; walking tasks enable floor contact and use land friction settings. A built-in checker texture and tiled material are assigned to the floor for visual scale and motion reference. The floor and light are added directly to the world:

```python
floor = ET.SubElement(worldbody, "geom")
floor.set("name", "floor")
floor.set("type", "plane")
floor.set("size", "5 5 0.1")
floor.set("pos", "0 0 -0.05")
```

The root body is created at position `0 0 0.6`, high enough to sit above the floor. Its `quat` attribute is derived from the root node's Euler `orientation`:

```python
root_body = self.create_body(
    worldbody,
    root_node,
    "0 0 0.6",
    quat=matrix_to_quat(euler_degrees_to_matrix(root_node.orientation)),
)
```

After creating the root body, `build()` calls `add_node_to_body()` to recursively fill in the body tree.

## Recursive Body Generation

The `add_node_to_body()` method is the heart of the script. It performs three jobs:

1. Add a joint for the current body part.
2. Add a box geometry for the current body part.
3. Recursively add child body parts.

### Adding Joints

If a node uses a free joint, the script adds a MuJoCo free joint:

```python
if node.joint_type == "free":
    joint = ET.SubElement(parent_xml, "joint")
    joint.set("type", "free")
    joint.set("name", self.new_joint_name(node.name))
```

A free joint gives the root body six degrees of freedom, allowing it to translate and rotate in the world.

If a node uses a hinge, slide, or ball joint, the script creates that joint and an optional motor. Hinge and slide joints use the connection axis directly. A ball joint has three rotational degrees of freedom and its single motor applies torque about the normalized connection axis:

```python
elif node.joint_type in {"hinge", "slide", "ball"}:
    joint_name = self.new_joint_name(node.name)
    joint = ET.SubElement(parent_xml, "joint")
    joint.set("type", node.joint_type)
    joint.set("name", joint_name)
    if node.joint_type != "ball":
        joint.set("axis", vec_to_str(joint_axis))

    motor = ET.SubElement(self.actuator_xml, "motor")
    motor.set("name", self.new_motor_name(joint_name))
    motor.set("joint", joint_name)
```

Each motor-enabled articulated joint receives one actuator. For ball joints, the motor gear is a three-component torque axis.

### Adding Geometry

Each body part receives a box-shaped geometry:

```python
geom = ET.SubElement(parent_xml, "geom")
geom.set("name", f"{parent_xml.get('name')}_geom")
geom.set("size", vec_to_str(node.size))
geom.set("rgba", "0.933333 0.603922 0.301961 1")
```

The default geometry type is already set to `box` in the `<default>` section, so this code only needs to set the size and color.

### Tracking Recursion Depth

`next_depths()` returns a copy of the `current_depths` dictionary with the current node's depth recorded:

```python
next_depths = dict(current_depths)
next_depths[node_name] = node_depth
```

This tracks how many times each node type has appeared along the current branch. Copying the dictionary is important because each recursive branch should track its own path independently.

Before adding a child node, the code checks the child's recursion limit:

```python
child_depth = current_depths.get(child_node.name, 0)
if child_depth >= child_node.recursive_limit:
    continue
```

For the self-recursive `segment` node, this check stops expansion after ten segments.

### Adding Children

For each allowed connection, the code creates a nested MuJoCo `<body>`:

```python
base_body_pos = _surface_attachment_position(
    parent_size=effective_size,
    parent_geom_center=geom_center,
    parent_face=conn.parent_face,
    surface_uv=conn.surface_uv,
)
base_rotation = euler_degrees_to_matrix(conn.orientation)
child_logical_path = (*logical_path, connection_index)
for local_reflection in _symmetry_reflections(conn.symmetry):
    child_reflection = _compose_reflections(reflection, local_reflection)
    child_body_pos = _reflect_point(base_body_pos, geom_center, child_reflection)
    child_rotation = _reflect_rotation_matrix(base_rotation, child_reflection)
    child_normal = _reflect_vector(FACE_NORMALS[conn.parent_face], child_reflection)
    child_geom_center = _child_geom_center_for_attachment(
        child_size,
        child_normal,
        child_rotation,
    )
    child_axis = _reflect_axial_vector(conn.axis, child_reflection)
    child_body = self.create_body(
        parent_xml,
        child_node,
        vec_to_str(child_body_pos),
        quat=matrix_to_quat(child_rotation),
    )
```

Then it recursively calls `add_node_to_body()` for that child:

```python
self.add_node_to_body(
    parent_xml=child_body,
    node=child_node,
    incoming_conn=conn,
    incoming_axis=child_axis,
    current_depths=current_depths,
    connection_orders=child_connection_orders,
    effective_size=child_size,
    geom_center=child_geom_center,
    reflection=child_reflection,
    logical_path=child_logical_path,
)
```

This recursive nesting turns the compact genotype graph into a full MuJoCo body hierarchy. The child body origin stays at the parent attachment point. The child body's `quat` carries the genetic orientation, and the child geom center is offset so the rotated box still touches the selected parent face. Reflection state propagates into descendants, while mirrored actuators share a logical path so their controller signals remain identical.

## Utility Function

```python
def vec_to_str(v):
    return " ".join(str(x) for x in v)
```

MuJoCo XML expects vectors as space-separated strings, such as `"0.25 0.15 0.1"`. This helper converts Python tuples into that XML-friendly format.

## Running a Creature

The `evc3d` command drives the whole pipeline. A typical session:

```bash
evc3d mutate --output mutated.json --mutations 3 --seed 42   # genotype -> mutated genotype
evc3d build --genotype mutated.json --task walking_x         # genotype -> MuJoCo XML
evc3d evaluate --genotype mutated.json --task walking_x      # simulate and score
evc3d view --genotype mutated.json --task walking_x          # watch it (window, or --mp4)
```

`Genotype.mutation()` prints which parameters changed. `PhenotypeBuilder(genotype, definition)` expands the genotype into MJCF XML for the task's environment and records one `ActuatorController` per articulated joint in `builder.actuator_controllers`.

During simulation, `control.apply_controller()` is the single entry point that writes motor commands each step. It looks up each controller's own motors by name, so a ball joint's three motors are all driven by that joint's controller:

- **Neural** (`control_mode = "neural"`, the default): a two-layer network per joint reads the joint's position and velocity plus the root body's orientation and velocity and a global oscillator input, `sin(global_control_freq * time)` shared by all joints, and outputs one command per motor. The weights come from the connection gene, so they evolve with the body.
  The network shape is genotype-wide: `neural_hidden_size` (default 16) and `neural_features`, a `NeuralSpec` (`controller_spec.py`). The default is the original layout: 13 inputs for hinge/slide joints (bias, joint angle and velocity, root up vector, root linear and angular velocity, oscillator) and 18 for ball joints. Optional features append inputs in a fixed order: `cos` (cosine of the oscillator), `parent_angle` (angle of the nearest articulated ancestor joint), `contact` (the joint's body touches the floor), `prev_output` (the joint's previous outputs) and `recurrent` (previous hidden activations). Value features keep the input size: `norm` squashes velocities with `tanh(v / scale)`, `local` expresses root up and velocities in the root body's frame, and `smooth` low-pass filters the outputs. Features that need memory (`prev_output`, `recurrent`, `smooth`) read it from a per-episode `NeuralRuntime`, which `create_brain_runtime` returns alongside the graph `BrainRuntime`. `genotype_io.configure_neural` switches a genotype to a new shape with zero weights.
- **Graph** (`control_mode = "graph"`): a Sims-style nested dataflow graph. `PhenotypeBuilder` records one `BrainInstance` per generated body part and `brain_compile.compile_brain` flattens the nested brain into one `BrainSpec`: every instance gets its own copy of its node gene's neurons, and `parent`/`child`/`global` sources are resolved to signal slots (unresolved sources read 0). Each episode creates a fresh `control.BrainRuntime` (`create_brain_runtime`), which reads the angle and contact sensors, runs two brain steps, and writes the effector outputs to `data.ctrl`. `apply_controller` skips graph controllers in its per-joint loop because the brain drives all of them together.
- **Sine** (`control_mode = "sine"`): each joint's motors follow `amp * sin(freq * t + phase)`, where `freq` is an angular frequency in rad/s: the genotype's `global_control_freq` times the connection's `control_freq` multiplier.

Evaluation (`evaluation.evaluate_task`) and viewing (`evc3d view`, via `scene.py`) build, place, and settle the creature the same way, so what you watch starts exactly like what was scored.

`evc3d evolve` scores every creature with the task's coarse physics (one physics step per 0.01 s control step), where creatures can evolve to score through integration error, for example by jiggling until they fly away. So by default it also re-scores the best creatures of each generation (as many as `--elite-count`) with finer physics (RK4, 4 physics steps per control step; `--verify-substeps`, `--verify-integrator`) and ranks them by that score (`evolution.verify_leading_creatures`). `--verify-top N` verifies N creatures, and `--no-verify-top` or `--verify-top 0` turns it off.

## Eyes and Light

A task whose environment sets `light_source=True` gets a `light_source` site in the world (a site, not a body, because bodies `1..n` must all be the creature). Every eye part senses it with three signals, computed by `light.eye_reading` in the eye's own frame:

- `light`: intensity `1 / (1 + (d / 1 m)^2)`, so 1 at the light and 0.5 one meter away.
- `lightaz`: azimuth of the light around the eye's `+X` axis, `atan2(u_y, u_x) / pi`, in `[-1, 1]` (it jumps from +1 to -1 directly behind the eye).
- `lightel`: elevation, `asin(u_z) / (pi / 2)`, in `[-1, 1]`.

The eye is a ball, so it senses in every direction, and nothing blocks the light. Mirrored parts stay proper rotations by flipping their local Z axis, so a mirrored eye multiplies its elevation by its reflection determinant (`EyeSpec.reflection_determinant`); a mirrored eye then reports the mirror image of what the original reports.

Both controller families can use eyes, with no genotype flag to switch on:

- **Graph brains** read the source items `light`, `lightaz` and `lightel`. They resolve only on eye parts (elsewhere they read 0), and any part can read an eye through the `child:` and `node:` scopes. Mutation offers every eye's signals to every part, and when the creature has eyes a re-pointed input picks an eye signal with probability `BRAIN_EYE_SOURCE_PROBABILITY` (0.3), since uniform choice among dozens of candidates rarely wires an eye to anything.
- **Neural networks** add `neural_eye_w1 @ eye_signals` to every joint network's hidden layer. Each joint reads the eyes nearest-first (by distance from its body in the episode's starting pose), so mirrored limbs read their own side's eye first: with mirrored eyes, a symmetric network then gives mirror-image commands for a light off to one side, which is what steering needs. Missing columns read as zero and extra ones are ignored, so a new eye changes nothing until mutation grows weights for it; mutation covers up to `MAX_NEURAL_EYES` (8) eyes.

## Mesh Body Parts

Besides the four MuJoCo primitives, a body part may be a mesh whose shape evolves. Each mesh kind is its own `shape`, with a matching mesh gene in `NodeGene.mesh`:

- `radial_mesh` (`RadialMeshGene.radii`): a fixed 42-vertex icosphere. Vertex i sits on the ray from the center through direction i, at fraction `radii[i]` (0.2 to 1) of the way to the size box, so all radii 1 is a polyhedron touching the box and every shape is star-shaped around the center.
- `hull_mesh` (`HullMeshGene.points`): the convex hull of 4 to 32 points in the unit cube; the points must span a solid.
- `superquadric` (`SuperquadricGene`): a superquadric with its polar axis along local X (the axis a child grows along), with two roundness `exponents`, a `taper` of Y and Z along X, a `bend` and a `twist`, stretched to fill the cube.

The mesh gene only describes the shape inside the unit cube `[-1, 1]^3`; the part's `size` gene stretches it to its half extents, as for a box. So size mutation, connection `scale`, the volume limits and attachment faces keep their meaning, and a shape mutation and a size mutation never interfere.

`PhenotypeBuilder` writes one `<mesh>` asset per generated mesh body (vertices already in the body frame) with `inertia="convex"`: MuJoCo collides a mesh as its convex hull, so mass comes from the hull too, and `evaluation` measures a mesh part's volume as the hull volume (`simulation.mesh_hull_volume`). A radial mesh may look non-convex; its dents show but do not change the physics. Hull meshes are written without faces, so MuJoCo draws their exact hull.

Children attach on the mesh surface: the usual size-box face point (`parent_face`, `surface_uv`) moves along the line to the geom center until it meets the mesh (`mesh.project_to_surface`), and a mesh child is shifted so that its own surface, not its box face, meets the joint. A mirrored copy uses the mirror image of the mesh (local Z flipped, like a mirrored body frame), so an asymmetric mesh gets a mirror-image partner.

Evolution reaches at most one mesh kind per run: `evc3d evolve --mesh-shape radial_mesh` (or `hull_mesh`, `superquadric`; also on `evc3d mutate`) lets shape mutations and fresh parts use that kind besides the simple shapes. A part turned mesh starts as a mesh that looks like its old shape (`genes.mesh_gene_for_primitive`); a mesh turned simple shape drops its mesh gene; parts never change from one mesh kind to another. Each mesh part adds `MESH_MUTATION_PATHS` (3) entries to the mutation pool, each applying one random operator (`mutation/mesh.py`): radial meshes nudge one radius, raise a smooth bulge or dent, smooth, or jitter; hull meshes move, add or remove a point; superquadrics perturb one exponent, taper, bend or twist. Without `--mesh-shape`, genotypes without meshes get no extra random draws, so earlier seeded runs reproduce exactly; a seed that already has mesh parts keeps evolving their mesh genes either way. `examples/mesh_radial.json`, `examples/mesh_hull.json` and `examples/mesh_superquadric.json` are the example creature with every part a mesh.

## Starting Walkers at Rest

`walking_x`, `walking_away` and `walking_jump` share `families.AtRestWalkingConfig`: settling does not end after a fixed time but once the creature has stayed on the floor with low root and joint speeds for `rest_seconds` (the thresholds are described under "Jumping"), and then its velocities are cleared. Before this, `walking_x` used a fixed one-second settle, and MAP-Elites found that more than half of a walking archive was rigid, motorless bodies still toppling when the episode began: contacts use condim 3, so rolling friction is ignored and rounded parts rolled through the whole episode, beating real walkers. Some creatures never fully stop for the same reason (they rock on ellipsoids), so `walking_x` and `walking_away` set `require_rest` false: at `max_settle_seconds` such a creature settles on for up to `DAMPED_RELAX_SECONDS` with its velocities decaying at `DAMPED_RELAX_RATE` per second (`simulation._damped_relax`), so it slides into the bottom of its swing; then its velocities are cleared and the episode starts. (Simply zeroing velocities at the timeout froze rockers partway up a swing, and with no rolling resistance that stored height kept them rocking about 0.4 m each way through the episode.) `walking_jump` keeps `require_rest` true, because its score is measured from a still takeoff. A creature balanced on an unstable pose can still topple once after the start; that gain is bounded by one fall and pays the height-loss penalty.

## Jumping

`walking_jump` uses the walking floor and gravity. Before the controller starts, `simulation.settle_model` waits at least one second and requires 0.25 consecutive seconds of floor contact with low velocities. The root's linear and angular speeds must each stay at or below 0.01 m/s and 0.01 rad/s respectively. Each joint velocity component must stay within 0.05 m/s or rad/s. Any motion above these thresholds or loss of contact restarts the quiet period. After 10 seconds without settling, the start fails. Once settled, the simulation clears residual velocities and resets the clock for both scoring and playback.

With `RolloutPolicy.track_jump_height`, the evaluator records the center of mass at every grounded step. While the creature is airborne, `_JumpHeightTracker` measures its rise above that last grounded height. The largest rise across all jumps is `jump_height` in meters and the default fitness. A creature that never leaves the floor scores zero. Landing posture has no effect on the default score.

The environment uses four physics steps per control step to resolve short pushes. `PhenotypeBuilder.add_motor` limits the absolute product of gear and control to `EnvironmentFamily.max_motor_effort` by reducing the gear in the generated model. The cap applies to each motor even if mutation widens its control range. For jumping it is 20 N·m for hinges and ball axes or 20 N for slides. Other tasks leave this field unset.

## The Light-Seeking Task

`swimming_target` uses the swimming physics plus a light source. Each genotype is scored on `target_episodes` (default 6) episodes, one per target, and the results are averaged (`RolloutPolicy.track_target`). Targets come in opposite pairs `+r*v` and `-r*v` around the starting center of mass, with a random 3D direction `v` and a distance `r` from `target_distance_range` per pair, all drawn from `target_seed`; the environment's initialization callback places the light for each episode.

Per step the creature has closed `d0 - max(d(t), reach_radius)` meters. Fitness is the time average of that, divided by the largest target distance, minus penalties for control energy, angular speed and volume, so arriving early and staying at the target score best; episodes never end early. The penalties are lighter than in other swimming tasks (no per-body penalty, energy weight 1e-7): with the usual ones, a single motionless body beats every creature that keeps the parts and movement sensing needs, and evolution never leaves it. Standing still would still tie the best a blind creature can do, and a creature whose motors mutate away never comes back, so stopping short of the target pays a stillness penalty of up to `still_weight` (0.05): after a grace period (`stall_grace_seconds`, 2 s, to get moving), every step on which the center of mass moved slower than `stall_min_speed` (0.005 m/s, near the slowest moving generation-0 creatures) over the last `stall_window_seconds` (1 s), before the target is first reached, counts as stalled (graded, fully at a standstill), and the penalty is `still_weight` times the share of such steps (`stall_fraction`, measured by `_TargetTracker`). A creature resting at the light pays nothing. It replaced (December 2026) an older rule that only checked how far an episode ended from its start (within 0.2 m paid the penalty): creatures learned to travel exactly that far and stop, and most runs sat for generations at 0.02 m/s (0.2 m per 10 s). Gentle blind movement escapes the penalty, so evolution keeps moving creatures and can select their light-dependent variations; the blind bound still holds for the closure term, so a positive score still requires using the eyes. For the same reason graph mutation offers every eye's light sources (`node:<eye>:light...`) to every part's brain, so one mutation can connect any motor to any eye. A stepping stone, `light_response_weight` (0.10 by default; 0 turns it off), rewards how far apart the creature ends up in the two episodes of each opposite pair (`pair_separation`, which `evaluate_task` computes once all episodes have run): a creature that ignores its eyes does the same in both and earns 0, while any light-dependent movement earns some, which counters evolution's pull toward creatures that barely move. At 0.25 or less, running away from the light earns nothing net. `evc3d evolve --light-response-schedule START,END` changes the weight linearly over the generations, and `--still-weight`, `--stall-min-speed`, `--stall-grace-seconds` and `--stall-window-seconds` set the stillness penalty. Because `|p - r*v| + |p + r*v| >= 2r` for any position `p`, a creature that ignores its eyes closes at most 0 on each pair at every step, so only sensing scores well. `evc3d evolve` draws new targets every generation (`--target-resample fixed` keeps them), and `evc3d view --target-index K` shows one target.

`walking_target` is the same task on the walking world (gravity, a contact floor, the walking start rules, height-loss penalty and height-drop disqualification). A walker cannot climb, so its targets lie on a horizontal ring at its height, are placed once it has settled onto the floor (`EnvironmentFamily.settled_callback`, so the pairs are centred where the episode really starts), and distances are measured along the floor. Both tasks get their shared pieces from the helper module `evolution_tasks/targets.py`.

## The Cube Contest

`walking_cube` is the head-to-head task of Sims, "Evolving 3D Morphology and Behavior by Competition" (1994). Two walkers start on opposite sides of a cube and compete for control of it. A creature's fitness depends on its opponent, so the task is declared with `RolloutPolicy.contest` and a genotype cannot be scored alone: `evaluate_task` refuses it, and `evolution.evaluate_population` hands the whole generation to `competition.evaluate_contest`. Everything after scoring (sorting, tournament selection, mutation, checkpoints) is unchanged, because the unit of evolution is still one genotype with one fitness.

**One match** (`match.py`). `PhenotypeBuilder` takes a `name_prefix` and `collision_bits` and can add companion creatures and an arena callback to one model, so `build_match` builds the first creature (`a_` names), the second (`b_`) and the cube (with a tiny probe geom at its center) together. `Match.start` turns the second creature 180 degrees about Z, lifts each to the floor clearance and lets each relax under gravity far from the cube until it rests on the floor (`rest_speed`, at most `max_settle_seconds`; a creature that cannot, for example one thrown into the air by overlapping parts pushing each other apart under `--self-collision`, fails, because it would start airborne with stored energy), then slides each along X, at rest, until its nearest part is `start_gap` from the cube's near face (Sims's "starting zones": creatures cannot win by sprawling or falling toward the cube while settling, a loophole an earlier version had). `Match.run` steps both controllers each control step and ends early when nothing has moved for `idle_stop_seconds`. Per creature it measures the shortest distance from its surface to the cube's center, whether it touches the cube, and whether it touches it from the side opposite its center of mass (wrapped around it); that last case multiplies its distance by `control_distance_factor`. The task's fitness callback is Sims's relative score, `1 + (d_opponent - d_own) / (d_own + d_opponent)` (0 to 2, 1 for a tie, the two creatures' scores summing to 2), minus the usual body-count, volume and energy penalties.

**Collision.** Walking creatures normally do not collide with each other (they all share one type bit), and swimming worlds have no collisions at all. A contest needs creature-floor, creature-cube and creature-creature contact, but still not contact between parts of one creature unless `--self-collision`. So the second creature gets its own type bit (`OPPONENT_BIT`) that the first creature and the cube collide with, set per geom (the model's geom default belongs to the first creature). `has_nonparent_self_collision` only counts contacts inside one kinematic tree, so an opponent's touch is never a self-collision.

**Failures** are blamed on one creature where possible (unbuildable, numerically unstable by its own state, a disallowed self-collision); the other is then scored as if the match ended in a tie at that moment, or gets no result when the match never started. A creature that fails in any of its matches gets that failure as its result.

**Pairing** (`competition.py`). Each of `opponents` rounds shuffles the generation and pairs neighbors, so every creature plays once per round against a different creature, with sides drawn at random (Sims's random pairing: `opponents * N / 2` matches per generation). A creature's fitness is the mean over its matches. The pairing is seeded by `config.pairing_seed`, which `evc3d evolve` derives from the run seed and the generation.

Because fitness is relative to each generation's opponents, it is not comparable across generations: `evolve` keeps the latest generation's best (not the highest ever) as `best_genotype.json`, and `--verify-top` does not apply. `evc3d evaluate --opponent B.json` plays one match, and `evc3d view --opponent B.json` shows one (the camera follows the cube; `--mp4` records it). Scene objects for viewing hold the second creature as `Scene.companions`.

## Predator and prey

`walking_predator_prey` uses the same two-creature match engine with
`RolloutPolicy.predator_prey`. The first walker is the predator and the
second is the prey. Inward-facing planes enclose the floor. Each walker
settles in its own half and then starts at rest. Distances to the planes
give the outermost surfaces used to set the starting gap along X. The
generation's pairing seed also varies the lateral offset. Both graph and
neural eye readers use the other root's `data.subtree_com` as their moving
source in place of a shared light site.

`_ChaseTracker` records contact at every physics step, excluding the world
and self contacts. It also measures mean horizontal separation and compares
it with the distance each walker would have seen from its starting position
along the opponent's actual path. Closing that distance helps the predator
and increasing it helps the prey. The bonus is `0.05 * tanh(max(0, gain))`
for mean gain in meters. This encourages movement even against weak rivals.
The main score is 75% contact fraction and 25% proximity for the predator,
with the remaining share for the prey. Each walker pays for its own control
effort, volume and body count.

`evaluate_contest` expects two equal halves, predators first. The scheduler
shuffles each half and rotates the pairings. An aborted match gives the
survivor no score. A walker left without scores tries an available opponent
of the other role. Evolution ranks, selects and mutates each half separately.
Predator checkpoints use the normal run paths and prey checkpoints use the
same names under `prey/`. The prey summary is nested under `prey` in each
row of `metrics.jsonl`.

## Quality-Diversity: MAP-Elites

`evc3d evolve --algorithm map-elites` replaces the generational GA with
MAP-Elites (Mouret & Clune 2015). Instead of ranking one population, it keeps
an archive: a grid over a few *descriptors*, numbers that say what kind of
creature something is rather than how good it is. Descriptors are numeric
fields of the task's result dataclass (`map_elites.numeric_result_fields`);
the default is `body_count` by `total_volume`, 20 by 20 bins, so the archive
is a map of body plans. Each cell holds the fittest creature found for it, so
a strong two-part creature cannot crowd out a weaker six-part one.

Generation 0 scores the usual initial population. Every later generation is a
batch of `--population-size` children: parents are drawn uniformly from the
filled cells, mutated with the same `mutate_quietly` the GA uses (redrawn
until the child differs from its parent, since an unchanged copy cannot
improve its cell), scored with `evaluate_population`, and inserted; a child
takes a cell only if it is empty or the child is strictly fitter. With
verification on (the default), every creature about to enter the archive is
first re-scored with the finer physics (`verify_candidates`), so occupants
always hold verified scores. Failed builds, disqualified creatures, and
non-finite values never enter.

Archive scores must stay comparable across batches, so contest tasks (fitness
relative to that generation's opponents), `--gradual-gravity-change`,
`--light-response-schedule`, and per-generation target resampling are
refused; target tasks keep fixed targets. Elites, tournaments and
`--record-mutant-type` do not apply. Besides the usual best-genotype files,
the run writes `archive/archive.json` (axes, coverage, QD-score, and each
cell's descriptor, fitness, metrics and genotype path) and one genotype per
cell under `archive/cells/`; any of them can be watched with `evc3d view`.
Each `metrics.jsonl` row adds `archive_filled`, `coverage` and `qd_score`.

## Generated Output

`evc3d build` writes `generated_creature.xml` by default. For the example genotype it contains:

- One root body with a free joint.
- The recursive body plan generated from `examples/example_genotype.json` (or a mutated copy from `evc3d mutate`).
- Two limb bodies attached to each segment.
- One motor for every motor-enabled hinge, slide, or ball joint.
- A floor plane, a light, and the task's physics settings (gravity, fluid, collisions).

The XML describes the body and world only; the controller runs in Python, so opening the file in MuJoCo's standalone viewer shows a limp creature. Use `evc3d view` to watch it move.

## Extension Points

Natural places to grow:

- Add crossover operations to combine two genotypes.
- Grow MAP-Elites: CVT archives for more than two or three descriptors, computed morphology descriptors (elongation, tree depth), or curiosity-weighted parent selection.
- Record mutation history across multiple mutation steps if longer evolutionary traces are needed.
- Add or tune fitness functions in the task-specific modules under `evolution_tasks/`. Current CLI tasks are `swimming_x`, `walking_x`, `flying_x`, `swimming_away`, `walking_away`, `walking_jump`, `flying_away`, `swimming_target`, `walking_target`, `walking_cube`, and `walking_predator_prey`; the `_x` variants reward positive X-axis progress, the `_away` variants reward average speed away from the starting point, and `swimming_target` rewards reaching and staying at a light source. Flying tasks start above the floor, use horizontal speed, penalize center-of-mass height loss and earlier ground contact, and add a bonus when no ground contact occurs. A new task is a single module whose filename is its task name and which contains its config and result dataclasses, fitness callback, rollout policy, and `TASK_DEFINITION` (failed evaluations get a generic result from `failed_result`); lazy loading then supplies CLI discovery, shared evaluation dispatch, environment selection, and result presentation metadata without registration side effects.

## Summary

The `evc3d` subcommands demonstrate the core loop of genotype mutation, genotype-to-phenotype generation, and MuJoCo simulation for an evolutionary virtual creature. A small recursive graph describes reusable body parts and controller parameters, `Genotype.mutation()` randomly perturbs that recipe while printing what changed, `PhenotypeBuilder` expands the mutated graph into MJCF XML, and MuJoCo loads the result for simulation.
