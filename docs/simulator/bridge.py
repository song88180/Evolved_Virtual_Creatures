"""Pyodide adapter for the subset of the Python MuJoCo API used by scene.py.

MuJoCo and Pyodide have separate WASM heaps. Cache immutable model arrays,
copy observations on demand and write control/placement inputs before stepping.
"""

import json
import sys
from types import SimpleNamespace

import numpy as np
from pyodide.ffi import to_js
from js import physics as mj, Float64Array


def _enum(group, names):
    return SimpleNamespace(**{key: getattr(group, key).value for key in names.split()})


mjtObj = _enum(mj.mjtObj, "mjOBJ_BODY mjOBJ_ACTUATOR mjOBJ_JOINT mjOBJ_SITE mjOBJ_GEOM")
mjtGeom = _enum(mj.mjtGeom, "mjGEOM_BOX mjGEOM_ELLIPSOID mjGEOM_CAPSULE mjGEOM_CYLINDER mjGEOM_SPHERE mjGEOM_MESH")
mjtJoint = _enum(mj.mjtJoint, "mjJNT_FREE mjJNT_HINGE mjJNT_SLIDE mjJNT_BALL")


class MjModel:
    @classmethod
    def from_xml_string(cls, xml):
        return cls(mj.MjModel.from_xml_string(xml))

    def __init__(self, raw):
        self.raw = raw
        self.ngeom, self.njnt, self.nbody = raw.ngeom, raw.njnt, raw.nbody
        opt = raw.opt
        self.opt = SimpleNamespace(timestep=opt.timestep)
        opt.delete()
        # Lighting and textures are handled entirely by Three.js.
        self.nlight = 0
        self.geom_matid = np.full(self.ngeom, -1)
        for key in ("body_mass body_rootid body_parentid body_jntadr body_jntnum "
                    "body_geomadr body_geomnum jnt_type jnt_bodyid jnt_dofadr "
                    "jnt_qposadr qpos0 geom_bodyid geom_type geom_dataid geom_rbound "
                    "site_sameframe").split():
            setattr(self, key, np.asarray(getattr(raw, key).to_py()))
        for key, width in [("geom_size", 3), ("geom_rgba", 4),
                           ("site_pos", 3), ("actuator_gear", 6)]:
            setattr(self, key, np.asarray(getattr(raw, key).to_py()).reshape(-1, width))
        self.nu = raw.nu
        # Mesh body parts (evc3d.mesh): read only when the model has meshes.
        self.nmesh = raw.nmesh
        for key, width in [("mesh_vertadr", 1), ("mesh_vertnum", 1), ("mesh_faceadr", 1),
                           ("mesh_facenum", 1), ("mesh_graphadr", 1), ("mesh_graph", 1),
                           ("mesh_vert", 3), ("mesh_face", 3)]:
            value = (np.asarray(getattr(raw, key).to_py()) if self.nmesh
                     else np.zeros(0, dtype=float if key == "mesh_vert" else int))
            setattr(self, key, value.reshape(-1, width) if width > 1 else value)

    def __del__(self):
        self.raw.delete()


class Contacts:
    def __init__(self, raw):
        self.geom1, self.geom2 = np.empty((2, raw.ncon), dtype=int)
        self.frame = np.empty((raw.ncon, 9))
        contacts = raw.contact
        for i in range(raw.ncon):
            c = contacts.get(i)
            self.geom1[i], self.geom2[i] = c.geom1, c.geom2
            self.frame[i] = np.asarray(c.frame.to_py())
            c.delete()
        contacts.delete()

    def __getitem__(self, i):
        a, b = self.geom1[i], self.geom2[i]
        return SimpleNamespace(geom1=a, geom2=b, geom=(a, b))


class MjData:
    def __init__(self, model):
        self.raw = mj.MjData.new(model.raw)
        self.ctrl = np.zeros(model.nu)
        self.refresh()

    def refresh(self):
        self.cache = {}
        self.time = self.raw.time
        self.ncon = self.raw.ncon

    def __getattr__(self, key):
        if key not in self.cache:
            if key == "contact":
                value = Contacts(self.raw)
            else:
                value = np.asarray(getattr(self.raw, key).to_py())
                if key not in ("qpos", "qvel", "qacc"):
                    width = 9 if key.endswith("mat") else 6 if key == "cvel" else 3
                    value = value.reshape(-1, width)
            self.cache[key] = value
        return self.cache[key]

    def __del__(self):
        self.raw.delete()


def mj_name2id(model, kind, name):
    return mj.mj_name2id(model.raw, kind, name)


def mj_forward(model, data):
    for key in ("qpos", "qvel"):
        if key in data.cache:
            getattr(data.raw, key).set(to_js(data.cache[key]))
    if model.site_pos.size:
        model.raw.site_sameframe.set(to_js(model.site_sameframe))
        model.raw.site_pos.set(to_js(model.site_pos.ravel()))
    data.raw.time = data.time
    mj.mj_forward(model.raw, data.raw)
    data.refresh()


def mj_step(model, data):
    data.raw.time = data.time
    data.raw.ctrl.set(to_js(data.ctrl))
    mj.mj_step(model.raw, data.raw)
    data.refresh()


def mju_mulQuat(result, a, b):
    out = Float64Array.new(4)
    mj.mju_mulQuat(out, to_js(a.tolist()), to_js(b.tolist()))
    result[:] = np.asarray(out.to_py())


def mj_geomDistance(model, data, a, b, limit, result):
    out = Float64Array.new(6)
    distance = mj.mj_geomDistance(model.raw, data.raw, int(a), int(b), limit, out)
    result[:] = np.asarray(out.to_py())
    return distance


sys.modules["mujoco"] = sys.modules[__name__]

from evc3d.evolution_tasks import task_definition
from evc3d.web_scene import WebScene, _read_upload
from dataclasses import replace


def dispatch(payload):
    global session
    message = json.loads(payload)
    if message["action"] == "preview":
        preview = WebScene(task_definition("swimming_x"), _read_upload(message["source"]["genotype"]))
        frame = preview.initial()
    elif message["action"] == "load":
        task = replace(task_definition(message["task"]))
        task.environment = replace(task.environment, physics_substeps=4)
        opponent = message.get("opponent")
        session = WebScene(task, _read_upload(message["source"]["genotype"]),
                           _read_upload(opponent["genotype"]) if opponent else None)
        frame = session.initial()
    else:
        frame = session.advance(message["steps"], message.get("light"), message.get("move"))
    return json.dumps(frame, allow_nan=False)
