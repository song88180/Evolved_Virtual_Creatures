"""Transport-independent viewer. Runs natively and inside the Pages worker."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .genotype_io import load_genotype_from_json
from .light import LIGHT_SOURCE_SITE
from .match import CUBE_GEOM
from .scene import prepare_scene, step_scene
from .simulation import lift_to_floor_clearance, root_free_joint


def _read_upload(value):
    # Reuse all schema migrations and validation in the existing file loader.
    if not isinstance(value, dict):
        raise ValueError("Choose a genotype JSON object.")
    if not 1 <= value.get("neural_hidden_size", 16) <= 1024:
        raise ValueError("Expected 1 to 1024 hidden units.")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "creature.json"
        path.write_text(json.dumps(value))
        return load_genotype_from_json(path)


class WebScene:
    """One viewer session with fixed geometry and changing world transforms."""

    def __init__(self, definition, genotype, opponent=None):
        self.definition = definition
        self.mode = genotype.control_mode
        self.scene = prepare_scene(genotype, definition, opponent=opponent)
        model = self.scene.model
        self.light = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, LIGHT_SOURCE_SITE)
        cube = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, CUBE_GEOM)
        self.indices = [
            i for i in range(model.ngeom)
            if model.geom_bodyid[i] and model.geom_rgba[i, 3] > 0
        ]
        if definition.rollout_policy.predator_prey:
            self.indices.extend(
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rail_" + name)
                for name in ("west", "east", "south", "north")
            )
        self.geometry = []
        self.roots = {}
        first = model.body_rootid[model.geom_bodyid[self.indices[0]]]
        for i in self.indices:
            root = model.body_rootid[model.geom_bodyid[i]]
            role = "cube" if i == cube else "a" if root == first else "b"
            if root == 0:
                role = "wall"
            elif role != "cube":
                self.roots[role] = root
            spec = [int(model.geom_type[i]), model.geom_size[i].tolist(), role]
            if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                # Mesh body parts: vertices (geom frame) and triangles.
                mesh = int(model.geom_dataid[i])
                vertices = model.mesh_vert[
                    model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]
                ]
                faces = model.mesh_face[
                    model.mesh_faceadr[mesh]:model.mesh_faceadr[mesh] + model.mesh_facenum[mesh]
                ]
                spec += [
                    [round(float(value), 6) for value in vertices.ravel()],
                    [int(value) for value in faces.ravel()],
                ]
            self.geometry.append(spec)
        self.failure = None

    def initial(self):
        """Describe the model once, including its settled starting frame."""
        model = self.scene.model
        return dict(
            self.advance(0),
            geometry=self.geometry,
            mode=self.mode,
            motors=int(model.nu),
            dt=model.opt.timestep * self.definition.environment.physics_substeps,
            floor=float(self.scene.data.geom_xpos[self.scene.floor_geom_id, 2])
            if self.scene.floor_geom_id >= 0 else 0,
        )

    def _move_creature(self, move):
        role = move.get("role") if isinstance(move, dict) else None
        if not isinstance(role, str) or role not in self.roots:
            raise ValueError("Unknown creature.")
        pos = np.asarray(move.get("position"), dtype=float)
        if pos.shape != (3,) or not np.all(np.abs(pos) < 1e5):
            raise ValueError("Invalid creature position.")
        model, data = self.scene.model, self.scene.data
        root = self.roots[role]
        joint = root_free_joint(model, root)
        if joint is None:
            raise ValueError("Creature has no free root joint.")
        # Translate the entire articulated tree without changing its joint angles.
        q = model.jnt_qposadr[joint]
        v = model.jnt_dofadr[joint]
        data.qpos[q:q + 3] = pos
        data.qvel[v:v + 3] = 0
        mujoco.mj_forward(model, data)
        if self.scene.floor_geom_id >= 0:
            lift_to_floor_clearance(model, data, self.scene.floor_geom_id, 0, root)

    def advance(self, steps, light=None, move=None):
        """Advance a bounded batch, optionally moving the target or a creature."""
        if type(steps) is not int or not 0 <= steps <= 25:
            raise ValueError("Expected 0 to 25 control steps.")
        scene = self.scene
        if light is not None:
            pos = np.asarray(light, dtype=float)
            if self.light < 0 or pos.shape != (3,) or not np.all(np.abs(pos) < 1e5):
                raise ValueError("Invalid light position.")
            scene.model.site_pos[self.light] = pos
            mujoco.mj_forward(scene.model, scene.data)
        if move is not None:
            self._move_creature(move)
        for _ in range(steps):
            if self.failure:
                break
            self.failure = step_scene(scene, self.definition)
        if self.failure:
            raise ValueError(self.failure)
        data = scene.data
        transforms = np.concatenate(
            (data.geom_xpos[self.indices], data.geom_xmat[self.indices]), axis=1
        )
        return dict(
            time=float(data.time),
            poses=transforms.round(7).tolist(),
            center=data.xpos[scene.root_body_id].tolist(),
            roots={role: data.xpos[root].tolist() for role, root in self.roots.items()},
            light=data.site_xpos[self.light].tolist() if self.light >= 0 else None,
            signals=data.ctrl[:32].round(4).tolist(),
        )
