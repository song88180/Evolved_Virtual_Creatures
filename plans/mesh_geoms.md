# Plan: evolvable mesh body parts

Branch: `mesh-geoms`. Status: implemented (steps 1-5); see "As built" at the end.

## Decisions so far

| Question | Decision |
|---|---|
| Mesh representation | Implement all three, each a separate shape, so they can be compared: `radial_mesh` (radial icosphere), `hull_mesh` (free point cloud), `superquadric` (parametric) |
| Non-convex physics | Convex hull only (MuJoCo default). The visual mesh may be non-convex; collision, mass and volume use the hull |
| Child attachment | Keep `parent_face` + `surface_uv` genes; project the box-face point onto the mesh surface |
| Radial resolution | 42 vertices (icosphere level 1) |
| Root part | May be a mesh |
| Limits | Up to 32 hull points; radial minimum radius 0.2 |
| Size gene | Meshes keep the separate `size` gene; the mesh gene only stores shape in the unit cube |
| Mesh kinds per run | One run allows at most one mesh kind, chosen by `--mesh-shape`, alongside the simple geoms. Shape mutation moves between simple geoms and that one mesh kind, never between mesh kinds |
| Enabling | Opt-in. With the option off there are no extra random draws, so old runs replay exactly |

## 1. Genes (`evc3d/genes.py`)

- New constant `MESH_SHAPES = ("radial_mesh", "hull_mesh", "superquadric")`.
  `BODY_SHAPES` stays as it is (its order feeds the random choices).
  `ALL_SHAPES` gains `MESH_SHAPES`.
- New dataclass `MeshGene` on `NodeGene` (`mesh: MeshGene | None`; it is set
  exactly when `shape` is a mesh shape). The geometry lives in a unit cube
  [-1, 1]^3 and is scaled by `size` (half-extents). This way `size` mutation,
  `conn.scale` recursion, the volume limits and box-face attachment all keep
  their meaning.
  - `radial_mesh`: `radii: tuple[float, ...]`, one value per vertex of a fixed
    icosphere (subdivision level 1, so 42 vertices), each clamped to
    [`MIN_RADIUS` = 0.2, 1]. Vertex i = radius_i * unit_dir_i.
  - `hull_mesh`: `points: tuple[tuple[float,float,float], ...]`, 4 to `MAX_HULL_POINTS`
    (32) points in [-1, 1]^3, not all coplanar (validated).
  - `superquadric`: `exponents: (e1, e2)` in [0.1, 4]; `taper: (tx, ty)` in [-1, 1];
    `bend: float`; `twist: float` (degrees). Tessellated at fixed resolution.
- `normalize_size` stays per-axis for mesh shapes, like a box.
- New module `evc3d/mesh.py` (MuJoCo-free, numpy only): icosphere generation
  (cached), `mesh_vertices(node_mesh) -> (V, F)` for each kind, normalization so
  the vertices fill the unit cube (bounding box = size box), ray–mesh
  intersection, and reflection of vertices.

## 2. Genotype I/O (`evc3d/genotype_io.py`)

- Serialize `mesh` as a nested JSON object with a `kind` field. Old genotypes
  have no `mesh`, and none is needed for primitive shapes, so no migration.

## 3. Phenotype (`evc3d/phenotype.py`)

- `add_geom`: for a mesh shape, emit one `<mesh name=... vertex=... face=...>`
  asset per generated body (inline vertices, no files). The vertices are already
  scaled by `effective_size` and offset by `geom_center`. Then emit
  `<geom type="mesh" mesh=...>`. Use `inertia="convex"` on the mesh so mass
  matches the collision hull.
- Symmetry: a mirrored copy reflects its local vertices by the accumulated
  `reflection` (det -1 flips face winding, so reverse the face order). This
  matters for asymmetric meshes; primitives never needed it.
- Attachment: `_surface_attachment_position` (parent side) and
  `_child_geom_center_for_attachment` (child side) get an optional mesh. Cast a
  ray from the box-face point toward the geom center (along -face normal) and
  use the first hit on the convex hull of the vertices. Fall back to the box
  point if the ray misses (degenerate mesh).
- Fluid: the ellipsoid fluid model works on any geom (it uses the equivalent
  inertia box), so nothing changes for swimming.

## 4. Volume and scoring (`evc3d/evaluation.py`)

- `_creature_body_volumes`: handle `mjGEOM_MESH`. Compute the hull volume from
  the compiled model (the body's mass divided by the geom density with
  `inertia="convex"`, or a numpy hull volume from `mesh.py`, whichever proves
  robust in tests).

## 5. Mutation (`evc3d/mutation/`)

- New option `mesh_shape: str | None = None`, passed through like
  `allow_eye_mutation` (`selection.py`, `evolution.py`, CLI). When it is None,
  path lists and random draws are identical to today.
- `shape` mutation (`values.py`, `body_shape`): choices = `BODY_SHAPES` + the
  run's one mesh shape. Primitive -> mesh creates a mesh gene that matches the
  old primitive (radial: ray-cast radii to the old surface; hull: sample the
  old surface; superquadric: box- or ellipsoid-like exponents), so a shape
  change does not jump far. Mesh -> primitive drops the gene. No mesh -> mesh
  conversion. A node whose mesh kind differs from the run's (e.g. a loaded
  seed) can still mutate its mesh gene and can turn into a primitive.
- New mutable path `("node", name, "mesh")` for nodes with a mesh. One draw
  picks an operator, chosen per kind:
  - radial: Gaussian nudge of one radius; bump a vertex and its neighbors (a
    smooth local bulge or dent, Gaussian falloff over geodesic distance);
    Laplacian smoothing step; global noise at small std.
  - hull: move one point; add a point (near an existing one, or random);
    remove a point (keep >= 4 and non-degenerate).
  - superquadric: perturb one parameter (same std logic as the other
    continuous fields).
  - All operators renormalize to the unit cube and clamp the ranges.
- `fresh node` (`topology.py`): with mesh shapes allowed, a new node may pick a
  mesh shape with a random gene.
- Constants (stds, limits, point counts) go in `mutation/settings.py`.

## 6. CLI and config

- `evc3d evolve --mesh-shape {radial_mesh,hull_mesh,superquadric}` (default:
  none, so only simple geoms), in `cli/args.py`'s mutation options, also
  accepted by `evc3d mutate`. Saved in the run config and printed by
  `run_header.py`. `evaluate`, `build` and `view` need no option: they accept
  any genotype containing any mesh kind.
- `examples/`: one seed genotype per mesh kind (e.g. `swimmer_radial_mesh.json`).

## 7. Viewer, video, docs

- Viewer and video need nothing beyond the phenotype XML (mesh assets render).
  Check that shadows and colors look right.
- `docs/index.html` (concept), `docs/api-reference.json` (new public names),
  `CODE_EXPLANATION.md`, `AGENTS.md` file map (`mesh.py`).

## 8. Tests

- `tests/test_mesh.py`: icosphere, each kind's vertices are in the unit cube,
  ray projection, reflection winding, hull degeneracy checks.
- `test_genes.py` / `test_genotype_io.py`: validation and round-trip.
- `test_phenotype.py`: model compiles for each kind; children sit on the
  surface; mirrored copies are mirror images.
- `test_evaluation.py`: mesh volume ≈ the analytic value (a radial mesh with
  all radii 1 ≈ the sphere's volume within the tessellation error).
- `test_genotype_mutation.py`: with no mesh shapes allowed, mutation sequences
  are unchanged (fixed-seed regression); each operator keeps the gene valid.
- Run: `conda run -n mujoco --no-capture-output python -m pytest`.

## Suggested order

1. `mesh.py` + `MeshGene` + I/O + phenotype emission (static meshes compile and render).
2. Surface projection and symmetry reflection.
3. Volume.
4. Mutation operators + gating + CLI.
5. Seeds, a short evolve run per kind, docs.

## Open questions

None at the moment.

## As built (differences from the draft above)

- Radial vertices sit at fraction `radii[i]` of the way from the center to the
  size box along each direction (not on a unit sphere), so all radii 1 is a
  polyhedron touching the box and `size` stays a strict bounding box.
- Mesh constants and gene dataclasses (`RadialMeshGene`, `HullMeshGene`,
  `SuperquadricGene`, `mesh_gene_for_primitive`) are in `genes.py`; the numpy
  geometry is in `evc3d/mesh.py` and imported lazily, so genotype code without
  meshes still never loads numpy (an existing test requires this).
- `--mesh-shape` is a mutation option (also on `evc3d mutate`), not a task
  config field; it is saved in `config.json` and the run header.
- Projection aims at the geom center, then at the vertex centroid (a hull that
  misses the center), then keeps the box point.
- Mirrored copies flip local z of the mesh and of the child attachment point,
  so an asymmetric mesh gets an exact mirror-image partner.
- Mesh volume is the hull volume read back from MuJoCo's compiled hull
  (`simulation.mesh_hull_volume`); it equals mass / density.
- Each mesh part contributes `MESH_MUTATION_PATHS` (3) entries to the mutation
  pool; a seed with mesh parts evolves them even without `--mesh-shape`.
- The browser viewer (`docs/simulator`) draws mesh geoms too (bridge reads mesh
  arrays only when the model has meshes).
- Seeds: `examples/mesh_radial.json`, `mesh_hull.json`, `mesh_superquadric.json`.

