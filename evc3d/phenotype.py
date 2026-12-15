from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np

from .brain_compile import BrainInstance, compile_brain
from .constants import FACE_NORMALS
from .evolution_tasks.shared import TaskDefinition
from .controller_spec import (
    BALL_NEURAL_AXES,
    ActuatorController,
    BrainSpec,
    EyeSpec,
    normalized_neural_parameters,
)
from .genes import (
    ATTACHMENT_FACES,
    EYE_PART,
    EYE_SHAPE,
    MESH_SHAPES,
    SYMMETRY_PLANES,
    ConnectionGene,
    NodeGene,
    euler_degrees_to_matrix,
)
from .light import LIGHT_SOURCE_SITE
from .mesh import body_mesh, mesh_xml_arrays, project_to_surface
from .genotype import Genotype
from .graph_analysis import (
    GenotypeGraphAnalyzer,
    PhenotypeBodyLimitExceeded,
)

PLANE_REFLECTIONS = {
    "xy": (1.0, 1.0, -1.0),
    "xz": (1.0, -1.0, 1.0),
    "yz": (-1.0, 1.0, 1.0),
}
IDENTITY_REFLECTION = (1.0, 1.0, 1.0)
# A mesh body part's mesh in its body frame: (vertices, faces) arrays.
BodyMesh = Tuple[np.ndarray, np.ndarray]
DEFAULT_ARTICULATED_ROOT_AXIS = (0.0, 1.0, 0.0)
BODY_RGBA = "0.933333 0.603922 0.301961 1"
EYE_RGBA = "0.1 0.1 0.12 1"
LIGHT_SOURCE_RGBA = "1 0.92 0.3 1"
LIGHT_SOURCE_RADIUS = 0.08
# -----------------------------
# 2. Genotype -> MJCF phenotype
# -----------------------------

class PhenotypeBuilder:
    def __init__(
        self,
        genotype: Genotype,
        definition: TaskDefinition,
        name_prefix: str = "",
        collision_bits: Tuple[int, int] | None = None,
    ):
        """Prepare to build ``genotype`` exactly as ``definition`` evaluates it.

        ``name_prefix`` starts every body, joint, and motor name, so several
        creatures can share one model (see ``build``'s ``companions``).
        ``collision_bits`` is an optional ``(contype, conaffinity)`` pair for
        this creature's geoms in place of the environment's.

        The task supplies the body limit (``config.max_body_count``), the physical
        environment, and the collision rule: body parts collide with each other
        when ``config.self_collision`` is set, and also whenever
        ``config.disallow_collision`` is set, since disqualifying collisions
        requires detecting them.
        """
        config = definition.config
        if config.max_body_count < 1:
            raise ValueError("max_body_count must be at least 1")
        self.genotype = genotype
        self.definition = definition
        self.max_body_count = config.max_body_count
        self.environment = definition.environment
        self.name_prefix = name_prefix
        self.collision_bits = collision_bits
        self.self_collision = config.self_collision or config.disallow_collision
        self.body_counter = 0
        self.joint_counter = 0
        self.motor_counter = 0
        self.mujoco_xml: Optional[ET.Element] = None
        self.actuator_xml: Optional[ET.Element] = None
        self.actuator_controllers: List[ActuatorController] = []
        self.control_orders: Dict[Tuple[int, ...], int] = {}
        # Graph control mode: one record per body part, and the compiled brain.
        self.brain_instances: List[BrainInstance] = []
        self.brain_spec: Optional[BrainSpec] = None
        self._brain_stack: List[int] = []
        # Every generated eye, in build order (light sensing, evc3d.light).
        self.eyes: List[EyeSpec] = []
        # MuJoCo name of the creature's root body; set by build().
        self.root_body_name: Optional[str] = None
        # MJCF <mesh> assets for mesh body parts: (name, shape, vertices,
        # faces). build() writes them, also for companions' creatures.
        self.mesh_assets: List[Tuple[str, str, object, object]] = []
        self.asset_xml: Optional[ET.Element] = None

    def new_body_name(self, node_name: str) -> str:
        self.body_counter += 1
        return f"{self.name_prefix}{node_name}_{self.body_counter}"

    def new_joint_name(self, node_name: str) -> str:
        self.joint_counter += 1
        return f"{self.name_prefix}{node_name}_joint_{self.joint_counter}"

    def new_motor_name(self, joint_name: str) -> str:
        self.motor_counter += 1
        return f"{joint_name}_motor_{self.motor_counter}"

    def build(
        self,
        companions: Sequence["PhenotypeBuilder"] = (),
        arena: Callable[[ET.Element], None] | None = None,
    ) -> str:
        """Return the MJCF of this creature in its task environment.

        ``companions`` are other builders (with their own ``name_prefix``)
        whose creatures are added to the same model, after this one; ``arena``
        is called with the worldbody last, to add anything else (a contest's
        cube). Both are for scenes with several creatures, whose root bodies
        are then all free bodies of the worldbody.
        """
        self.mujoco_xml = ET.Element("mujoco", model="genotype_creature")
        self.configure_model()

        worldbody = ET.SubElement(self.mujoco_xml, "worldbody")
        self.add_world_elements(worldbody)
        self.actuator_xml = ET.SubElement(self.mujoco_xml, "actuator")

        self.add_creature(worldbody, self.actuator_xml)
        for companion in companions:
            companion.add_creature(worldbody, self.actuator_xml)
        if arena is not None:
            arena(worldbody)
        for builder in (self, *companions):
            self.add_mesh_assets(builder.mesh_assets)

        ET.indent(self.mujoco_xml, space="  ")
        return ET.tostring(self.mujoco_xml, encoding="unicode")

    def add_creature(self, worldbody: ET.Element, actuator_xml: ET.Element) -> None:
        """Add this creature's bodies to ``worldbody`` and its motors to ``actuator_xml``."""
        GenotypeGraphAnalyzer(self.genotype, self.max_body_count).validate()
        self.actuator_xml = actuator_xml
        self.body_counter = 0
        self.joint_counter = 0
        self.motor_counter = 0
        self.actuator_controllers = []
        self.control_orders = {}
        self.brain_instances = []
        self.brain_spec = None
        self._brain_stack = []
        self.eyes = []
        self.mesh_assets = []

        root_node = self.genotype.nodes[self.genotype.root]
        root_body = self.create_body(
            worldbody,
            root_node,
            vec_to_str(self.environment.initial_root_position),
            quat=matrix_to_quat(euler_degrees_to_matrix(root_node.orientation)),
        )
        self.root_body_name = root_body.get("name")

        self.add_node_to_body(
            parent_xml=root_body,
            node=root_node,
            incoming_conn=None,
            incoming_axis=None,
            incoming_neural_axes=None,
            current_depths={},
            connection_orders={},
            effective_size=root_node.size,
            geom_center=(0.0, 0.0, 0.0),
            reflection=IDENTITY_REFLECTION,
            logical_path=(),
            mesh=_node_mesh(root_node, root_node.size, (0.0, 0.0, 0.0), False),
        )

        if self.genotype.control_mode == "graph":
            self.brain_spec = compile_brain(self.genotype, self.brain_instances)

    def configure_model(self):
        if self.mujoco_xml is None:
            raise RuntimeError("mujoco_xml must be initialized before configuring the model")

        compiler = ET.SubElement(self.mujoco_xml, "compiler")
        compiler.set("angle", "degree")

        option = ET.SubElement(self.mujoco_xml, "option")
        option.set("gravity", f"0 0 {self.environment.gravity:g}")
        option.set("density", f"{self.environment.fluid_density or 0:g}")
        option.set("viscosity", f"{self.environment.fluid_viscosity or 0:g}")
        physics_substeps = self.environment.physics_substeps
        timestep = self.environment.timestep
        option.set(
            "timestep",
            str(timestep if physics_substeps == 1 else timestep / physics_substeps),
        )
        if self.environment.integrator != "Euler":
            option.set("integrator", self.environment.integrator)

        self.add_assets()
        self.add_defaults()

    def add_assets(self):
        if self.mujoco_xml is None:
            raise RuntimeError("mujoco_xml must be initialized before adding assets")

        asset = ET.SubElement(self.mujoco_xml, "asset")
        self.asset_xml = asset
        texture = ET.SubElement(asset, "texture")
        texture.set("name", "floor_checker")
        texture.set("type", "2d")
        texture.set("builtin", "checker")
        texture.set("rgb1", "0.172549 0.286275 0.521569")
        texture.set("rgb2", "0.250980 0.458824 0.784314")
        texture.set("width", "512")
        texture.set("height", "512")

        material = ET.SubElement(asset, "material")
        material.set("name", "floor_material")
        material.set("texture", "floor_checker")
        material.set("texrepeat", "10 10")
        material.set("reflectance", "0")

    def add_mesh_assets(self, mesh_assets) -> None:
        """Write mesh body parts' ``<mesh>`` assets (see ``add_geom``).

        Mass and inertia come from the convex hull, which is also what MuJoCo
        collides, so a non-convex visual mesh does not change the physics.
        """
        if self.asset_xml is None:
            raise RuntimeError("add_assets must run before add_mesh_assets")
        for name, shape, vertices, faces in mesh_assets:
            vertices, faces = mesh_xml_arrays(shape, vertices, faces)
            mesh = ET.SubElement(self.asset_xml, "mesh")
            mesh.set("name", name)
            mesh.set("vertex", " ".join(f"{value:.6g}" for value in vertices.ravel()))
            if faces is not None:
                mesh.set("face", " ".join(str(int(index)) for index in faces.ravel()))
            mesh.set("inertia", "convex")

    def add_defaults(self):
        if self.mujoco_xml is None:
            raise RuntimeError("mujoco_xml must be initialized before adding defaults")

        default = ET.SubElement(self.mujoco_xml, "default")

        geom_default = ET.SubElement(default, "geom")
        geom_default.set("type", "box")
        geom_default.set("density", str(self.environment.body_density))
        geom_default.set("friction", vec_to_str(self.environment.body_friction))
        if self.environment.fluid_shape is not None:
            geom_default.set("fluidshape", self.environment.fluid_shape)
        if self.environment.fluid_coef is not None:
            geom_default.set("fluidcoef", vec_to_str(self.environment.fluid_coef))
        contype, conaffinity = self.collision_bits or (
            (
                self.environment.self_collision_contype,
                self.environment.self_collision_conaffinity,
            )
            if self.self_collision
            else (
                self.environment.creature_contype,
                self.environment.creature_conaffinity,
            )
        )
        geom_default.set("contype", str(contype))
        geom_default.set("conaffinity", str(conaffinity))

        joint_default = ET.SubElement(default, "joint")
        joint_default.set("limited", "true")
        joint_default.set("range", "-45 45")
        joint_default.set("damping", "2.0")

        motor_default = ET.SubElement(default, "motor")
        motor_default.set("ctrllimited", "true")

    def add_world_elements(self, worldbody: ET.Element):
        floor = ET.SubElement(worldbody, "geom")
        floor.set("name", "floor")
        floor.set("type", "plane")
        floor.set("size", vec_to_str(self.environment.floor_size))
        floor.set("pos", vec_to_str(self.environment.floor_position))
        floor.set("material", "floor_material")
        floor.set("contype", str(self.environment.floor_contype))
        floor.set("conaffinity", str(self.environment.floor_conaffinity))

        light = ET.SubElement(worldbody, "light")
        light.set("pos", "0 0 3")

        if self.environment.light_source:
            # A site, not a body: bodies 1..n must all be the creature. Sites
            # never collide; the task's initialization callback moves it.
            source = ET.SubElement(worldbody, "site")
            source.set("name", LIGHT_SOURCE_SITE)
            source.set("type", "sphere")
            source.set("size", str(LIGHT_SOURCE_RADIUS))
            source.set("pos", "0 0 0")
            source.set("rgba", LIGHT_SOURCE_RGBA)

    def create_body(
        self,
        parent_xml: ET.Element,
        node: NodeGene,
        pos: str,
        quat: Sequence[float] | None = None,
    ) -> ET.Element:
        if self.body_counter >= self.max_body_count:
            raise PhenotypeBodyLimitExceeded(
                "Maximum allowed number of bodies exceeded while "
                f"building XML: max_body_count is {self.max_body_count}."
            )

        body = ET.SubElement(parent_xml, "body")
        body.set("name", self.new_body_name(node.name))
        body.set("pos", pos)
        if quat is not None:
            body.set("quat", vec_to_str(quat))
        return body

    def add_node_to_body(
        self,
        parent_xml: ET.Element,
        node: NodeGene,
        incoming_conn: Optional[ConnectionGene],
        incoming_axis: Optional[Tuple[float, float, float]],
        incoming_neural_axes: Optional[Tuple[Tuple[float, float, float], ...]],
        current_depths: Dict[str, int],
        connection_orders: Dict[str, int],
        effective_size: Tuple[float, float, float],
        geom_center: tuple[float, float, float],
        reflection: Tuple[float, float, float],
        logical_path: Tuple[int, ...],
        mesh: Optional[BodyMesh] = None,
    ):
        """
        Add one phenotype body part from one genotype node.
        Then recursively add children according to connections.
        """
        node_depth = current_depths.get(node.name, 0) + 1
        self.register_brain_instance(parent_xml, node, incoming_conn)
        if node.part == EYE_PART:
            determinant = reflection[0] * reflection[1] * reflection[2]
            self.eyes.append(EyeSpec(parent_xml.get("name", ""), determinant))
            self.brain_instances[-1].is_eye = True
            self.brain_instances[-1].reflection_determinant = determinant

        self.add_joint(
            parent_xml,
            node,
            incoming_conn,
            incoming_axis,
            incoming_neural_axes,
            node_depth,
            logical_path,
        )
        self.add_geom(parent_xml, node, effective_size, geom_center, mesh)

        next_depths = self.next_depths(current_depths, node.name, node_depth)
        self._brain_stack.append(len(self.brain_instances) - 1)
        self.add_children(
            parent_xml,
            node,
            next_depths,
            connection_orders,
            effective_size,
            geom_center,
            reflection,
            logical_path,
            mesh,
        )
        self._brain_stack.pop()

    def register_brain_instance(
        self,
        body_xml: ET.Element,
        node: NodeGene,
        incoming_conn: Optional[ConnectionGene],
    ) -> None:
        """Record this body part for the graph brain (the part just created)."""
        parent = self._brain_stack[-1] if self._brain_stack else None
        instance = BrainInstance(
            node_name=node.name,
            body_name=body_xml.get("name", ""),
            connection_name=incoming_conn.name if incoming_conn else None,
            parent=parent,
        )
        index = len(self.brain_instances)
        self.brain_instances.append(instance)
        if parent is not None and incoming_conn is not None:
            self.brain_instances[parent].children.setdefault(
                incoming_conn.name, []
            ).append(index)

    def add_joint(
        self,
        parent_xml: ET.Element,
        node: NodeGene,
        incoming_conn: Optional[ConnectionGene],
        incoming_axis: Optional[Tuple[float, float, float]],
        incoming_neural_axes: Optional[Tuple[Tuple[float, float, float], ...]],
        node_depth: int,
        logical_path: Tuple[int, ...],
    ):
        if node.joint_type == "fixed":
            return
        if node.joint_type == "free":
            joint = ET.SubElement(parent_xml, "joint")
            joint.set("type", "free")
            joint.set("name", self.new_joint_name(node.name))
        elif node.joint_type in {"hinge", "slide", "ball"}:
            self.add_articulated_joint(
                parent_xml,
                node,
                incoming_conn,
                incoming_axis,
                incoming_neural_axes,
                node_depth,
                logical_path,
            )

    def add_articulated_joint(
        self,
        parent_xml: ET.Element,
        node: NodeGene,
        incoming_conn: Optional[ConnectionGene],
        incoming_axis: Optional[Tuple[float, float, float]],
        incoming_neural_axes: Optional[Tuple[Tuple[float, float, float], ...]],
        node_depth: int,
        logical_path: Tuple[int, ...],
    ):
        joint_name = self.new_joint_name(node.name)
        instance = self.brain_instances[-1]
        instance.joint_name = joint_name
        instance.joint_type = node.joint_type
        joint = ET.SubElement(parent_xml, "joint")
        joint.set("type", node.joint_type)
        joint.set("name", joint_name)
        joint.set("pos", "0 0 0")
        joint_axis = (
            incoming_axis
            if incoming_axis is not None
            else DEFAULT_ARTICULATED_ROOT_AXIS
        )
        if node.joint_type != "ball":
            joint.set("axis", vec_to_str(joint_axis))
        control_mode = self.genotype.control_mode
        if node.joint_type == "slide":
            joint.set("range", "-0.5 0.5")
        elif node.joint_type == "hinge" and control_mode in {"neural", "graph"}:
            joint.set("range", "-90 90")
        else:
            joint.set("range", "0 45")

        if incoming_conn is None or incoming_conn.motor_enabled:
            self.add_motor(
                joint_name=joint_name,
                joint_type=node.joint_type,
                joint_axis=joint_axis,
                incoming_conn=incoming_conn,
                neural_output_axes=incoming_neural_axes,
                node_depth=node_depth,
                logical_path=logical_path,
            )

    def add_motor(
        self,
        joint_name: str,
        joint_type: str,
        joint_axis: Sequence[float],
        incoming_conn: Optional[ConnectionGene],
        neural_output_axes: Optional[Tuple[Tuple[float, float, float], ...]],
        node_depth: int,
        logical_path: Tuple[int, ...],
    ):
        if self.actuator_xml is None:
            raise RuntimeError("actuator_xml must be initialized before adding motors")

        motor_gear = incoming_conn.motor_gear if incoming_conn else 10.0
        ctrlrange = incoming_conn.ctrlrange if incoming_conn else (-1.0, 1.0)
        # Both gear and control range evolve. Limit their product in the
        # generated model so scoring, playback and exported XML agree.
        limit = self.environment.max_motor_effort
        if limit is not None:
            peak_control = max(abs(value) for value in ctrlrange)
            if abs(motor_gear) * peak_control > limit:
                motor_gear = math.copysign(limit / peak_control, motor_gear)
        control_mode = self.genotype.control_mode
        control_amp = incoming_conn.control_amp if incoming_conn else 0.5
        # Sine angular frequency in rad/s: base rate times the connection's multiplier.
        control_freq = (
            self.genotype.global_control_freq
            * (incoming_conn.control_freq if incoming_conn else 4.0)
        )
        control_order = self.control_orders.setdefault(
            logical_path,
            len(self.control_orders),
        )
        control_phase = (
            incoming_conn.phase_for(node_depth, control_order)
            if incoming_conn
            else 0.0
        )

        motor_names = []
        motor_axes = (
            neural_output_axes or BALL_NEURAL_AXES
            if joint_type == "ball" and control_mode in {"neural", "graph"}
            else (joint_axis,)
        )
        for motor_axis in motor_axes:
            motor_name = self.new_motor_name(joint_name)
            motor = ET.SubElement(self.actuator_xml, "motor")
            motor.set("name", motor_name)
            motor.set("joint", joint_name)
            if joint_type == "ball":
                normalized_axis = _normalized_vector(motor_axis)
                motor.set(
                    "gear",
                    vec_to_str(component * motor_gear for component in normalized_axis),
                )
            else:
                motor.set("gear", str(motor_gear))
            motor.set("ctrlrange", vec_to_str(ctrlrange))
            motor_names.append(motor_name)

        instance = self.brain_instances[-1]
        instance.motor_names = tuple(motor_names)
        instance.ctrlrange = tuple(ctrlrange)

        neural_w1: tuple[tuple[float, ...], ...] = ()
        neural_b1: tuple[float, ...] = ()
        neural_w2: tuple[tuple[float, ...], ...] = ()
        neural_b2: tuple[float, ...] = ()
        if control_mode == "neural":
            if incoming_conn is None:
                neural_w1, neural_b1, neural_w2, neural_b2 = normalized_neural_parameters(
                    joint_type, (), (), (), (), self.genotype.neural_spec
                )
            else:
                neural_w1, neural_b1, neural_w2, neural_b2 = normalized_neural_parameters(
                    joint_type,
                    incoming_conn.neural_w1,
                    incoming_conn.neural_b1,
                    incoming_conn.neural_w2,
                    incoming_conn.neural_b2,
                    self.genotype.neural_spec,
                )

        self.actuator_controllers.append(
            ActuatorController(
                motor_names=tuple(motor_names),
                joint_name=joint_name,
                joint_type=joint_type,
                control_mode=control_mode,
                ctrlranges=tuple(ctrlrange for _ in motor_names),
                neural_w1=neural_w1,
                neural_b1=neural_b1,
                neural_w2=neural_w2,
                neural_b2=neural_b2,
                amp=control_amp,
                freq=control_freq,
                phase=control_phase,
                oscillator_freq=self.genotype.global_control_freq,
                neural_spec=self.genotype.neural_spec,
                neural_eye_w1=self._neural_eye_weights(incoming_conn),
            )
        )

    def _neural_eye_weights(
        self,
        incoming_conn: Optional[ConnectionGene],
    ) -> tuple[tuple[float, ...], ...]:
        """The connection's eye weights, or none when they cannot apply."""
        if (
            self.genotype.control_mode != "neural"
            or incoming_conn is None
            or len(incoming_conn.neural_eye_w1) != self.genotype.neural_hidden_size
        ):
            return ()
        return incoming_conn.neural_eye_w1

    def add_geom(
        self,
        parent_xml: ET.Element,
        node: NodeGene,
        size: Sequence[float],
        geom_center: tuple[float, float, float],
        mesh: Optional[BodyMesh] = None,
    ):
        geom = ET.SubElement(parent_xml, "geom")
        geom.set("name", f"{parent_xml.get('name')}_geom")
        geom.set("type", node.shape)
        if node.shape in MESH_SHAPES:
            # The vertices are already in the body frame, scaled and centered.
            mesh_name = f"{parent_xml.get('name')}_mesh"
            self.mesh_assets.append((mesh_name, node.shape, *mesh))
            geom.set("type", "mesh")
            geom.set("mesh", mesh_name)
        elif node.shape in {"capsule", "cylinder"}:
            radius = min(float(size[1]), float(size[2]))
            geom.set("size", str(radius))
            geom.set(
                "fromto",
                vec_to_str((
                    geom_center[0] - float(size[0]),
                    geom_center[1],
                    geom_center[2],
                    geom_center[0] + float(size[0]),
                    geom_center[1],
                    geom_center[2],
                )),
            )
        elif node.shape == EYE_SHAPE:
            geom.set("size", str(float(size[0])))
            geom.set("pos", vec_to_str(geom_center))
        else:
            geom.set("size", vec_to_str(size))
            geom.set("pos", vec_to_str(geom_center))
        geom.set("rgba", EYE_RGBA if node.part == EYE_PART else BODY_RGBA)
        if self.collision_bits is not None:
            # Per geom: the model's geom default belongs to the first creature.
            geom.set("contype", str(self.collision_bits[0]))
            geom.set("conaffinity", str(self.collision_bits[1]))

    def next_depths(
        self,
        current_depths: Dict[str, int],
        node_name: str,
        node_depth: int,
    ) -> Dict[str, int]:
        next_depths = dict(current_depths)
        next_depths[node_name] = node_depth
        return next_depths

    def add_children(
        self,
        parent_xml: ET.Element,
        node: NodeGene,
        current_depths: Dict[str, int],
        connection_orders: Dict[str, int],
        effective_size: Tuple[float, float, float],
        geom_center: tuple[float, float, float],
        reflection: Tuple[float, float, float],
        logical_path: Tuple[int, ...],
        mesh: Optional[BodyMesh] = None,
    ):
        for connection_index, connection_name in enumerate(node.child_connections):
            conn = self.genotype.connections[connection_name]
            if conn.terminal_only and not self.is_terminal_node(node, current_depths):
                continue

            child_node = self.genotype.nodes[conn.child]
            if not self.can_add_child(child_node, current_depths):
                continue

            connection_key = connection_name
            connection_order = connection_orders.get(connection_key, 0) + 1
            child_size = (
                child_node.size  # eyes keep their fixed size
                if child_node.part == EYE_PART
                else tuple(
                    dimension * conn.scale ** (connection_order - 1)
                    for dimension in child_node.size
                )
            )
            child_connection_orders = dict(connection_orders)
            child_connection_orders[connection_key] = connection_order
            base_body_pos = _surface_attachment_position(
                parent_size=effective_size,
                parent_geom_center=geom_center,
                parent_face=conn.parent_face,
                surface_uv=conn.surface_uv,
            )
            base_rotation = euler_degrees_to_matrix(conn.orientation)
            child_logical_path = (*logical_path, connection_index)
            for local_reflection in _symmetry_reflections(conn.symmetry):
                child_reflection = _compose_reflections(
                    reflection,
                    local_reflection,
                )
                child_body_pos = _reflect_point(
                    base_body_pos,
                    geom_center,
                    local_reflection,
                )
                if mesh is not None:
                    # Attach on the mesh surface, not on its size box.
                    child_body_pos = project_to_surface(*mesh, child_body_pos, geom_center)
                child_rotation = _reflect_rotation_matrix(
                    base_rotation,
                    local_reflection,
                )
                child_mirrored = (
                    child_reflection[0] * child_reflection[1] * child_reflection[2] < 0
                )
                if child_node.shape in MESH_SHAPES:
                    child_geom_center, child_mesh = _attached_child_mesh(
                        child_node,
                        child_size,
                        conn.child_surface_uv,
                        child_mirrored,
                    )
                else:
                    child_mesh = None
                    child_geom_center = _child_geom_center_for_attachment(
                        child_size,
                        conn.child_surface_uv,
                    )
                child_axis = (
                    _reflect_vector(conn.axis, local_reflection)
                    if child_node.joint_type == "slide"
                    else _reflect_axial_vector(conn.axis, local_reflection)
                )
                child_neural_axes = tuple(
                    (
                        _reflect_vector(axis, local_reflection)
                        if child_node.joint_type == "slide"
                        else _reflect_axial_vector(axis, local_reflection)
                    )
                    for axis in conn.neural_output_axes
                )
                child_body = self.create_body(
                    parent_xml,
                    child_node,
                    vec_to_str(child_body_pos),
                    quat=matrix_to_quat(child_rotation),
                )

                self.add_node_to_body(
                    parent_xml=child_body,
                    node=child_node,
                    incoming_conn=conn,
                    incoming_axis=child_axis,
                    incoming_neural_axes=child_neural_axes,
                    current_depths=current_depths,
                    connection_orders=child_connection_orders,
                    effective_size=child_size,
                    geom_center=child_geom_center,
                    reflection=child_reflection,
                    logical_path=child_logical_path,
                    mesh=child_mesh,
                )

    def is_terminal_node(
        self,
        node: NodeGene,
        current_depths: Dict[str, int],
    ) -> bool:
        return current_depths.get(node.name, 0) >= node.recursive_limit

    def can_add_child(
        self,
        child_node: NodeGene,
        current_depths: Dict[str, int],
    ) -> bool:
        child_depth = current_depths.get(child_node.name, 0)
        return child_depth < child_node.recursive_limit


def _symmetry_reflections(
    symmetry: Sequence[str],
) -> List[Tuple[float, float, float]]:
    reflections = [IDENTITY_REFLECTION]
    for plane in SYMMETRY_PLANES:
        if plane not in symmetry:
            continue
        plane_reflection = PLANE_REFLECTIONS[plane]
        reflections += [
            _compose_reflections(reflection, plane_reflection)
            for reflection in reflections
        ]
    return reflections


def _compose_reflections(
    first: Sequence[float],
    second: Sequence[float],
) -> Tuple[float, float, float]:
    return tuple(a * b for a, b in zip(first, second))


def _reflect_point(
    point: Sequence[float],
    origin: Sequence[float],
    reflection: Sequence[float],
) -> Tuple[float, float, float]:
    return tuple(
        center + sign * (coordinate - center)
        for coordinate, center, sign in zip(point, origin, reflection)
    )


def _reflect_vector(
    vector: Sequence[float],
    reflection: Sequence[float],
) -> Tuple[float, float, float]:
    return tuple(component * sign for component, sign in zip(vector, reflection))


def _reflect_axial_vector(
    vector: Sequence[float],
    reflection: Sequence[float],
) -> Tuple[float, float, float]:
    determinant = reflection[0] * reflection[1] * reflection[2]
    return tuple(
        determinant * component * sign
        for component, sign in zip(vector, reflection)
    )


def _surface_attachment_position(
    parent_size: Sequence[float],
    parent_geom_center: Sequence[float],
    parent_face: str,
    surface_uv: Sequence[float],
) -> Tuple[float, float, float]:
    try:
        normal = FACE_NORMALS[parent_face]
    except KeyError as exc:
        valid_faces = ", ".join(ATTACHMENT_FACES)
        raise ValueError(
            f"Unknown parent face {parent_face!r}; expected one of {valid_faces}"
        ) from exc

    normal_axis = next(index for index, value in enumerate(normal) if value)
    tangent_axes = [axis for axis in range(3) if axis != normal_axis]
    joint_pos = list(parent_geom_center)
    joint_pos[normal_axis] += normal[normal_axis] * parent_size[normal_axis]
    for coordinate, axis in zip(surface_uv, tangent_axes):
        joint_pos[axis] += coordinate * parent_size[axis]

    return tuple(joint_pos)


def _child_geom_center_for_attachment(
    child_size: Sequence[float],
    child_surface_uv: Sequence[float],
) -> Tuple[float, float, float]:
    return (
        float(child_size[0]),
        -float(child_surface_uv[0]) * float(child_size[1]),
        -float(child_surface_uv[1]) * float(child_size[2]),
    )


def _node_mesh(
    node: NodeGene,
    size: Sequence[float],
    center: Sequence[float],
    mirrored: bool,
) -> Optional[BodyMesh]:
    if node.shape not in MESH_SHAPES:
        return None
    return body_mesh(node.shape, node.mesh, size, center, mirrored)


def _attached_child_mesh(
    child_node: NodeGene,
    child_size: Sequence[float],
    child_surface_uv: Sequence[float],
    mirrored: bool,
) -> Tuple[Tuple[float, float, float], BodyMesh]:
    """Place a mesh child so its surface, not its size box, meets the joint.

    The attachment point is the size box's -x face point at
    ``child_surface_uv``, moved onto the mesh toward the mesh's center; the
    mesh is then shifted so that point lands on the body origin. A mirrored
    copy uses the mirrored mesh and mirrored point, so it is the exact mirror
    image of the original copy.
    """
    vertices, faces = _node_mesh(child_node, child_size, (0.0, 0.0, 0.0), mirrored)
    z_sign = -1.0 if mirrored else 1.0
    box_point = (
        -float(child_size[0]),
        float(child_surface_uv[0]) * float(child_size[1]),
        z_sign * float(child_surface_uv[1]) * float(child_size[2]),
    )
    surface_point = project_to_surface(vertices, faces, box_point, (0.0, 0.0, 0.0))
    center = tuple(-value for value in surface_point)
    return center, (vertices + center, faces)


def _reflect_rotation_matrix(
    rotation: Sequence[Sequence[float]],
    reflection: Sequence[float],
) -> Tuple[Tuple[float, float, float], ...]:
    determinant = reflection[0] * reflection[1] * reflection[2]
    column_signs = (1.0, 1.0, determinant)
    return tuple(
        tuple(
            reflection[row] * rotation[row][column] * column_signs[column]
            for column in range(3)
        )
        for row in range(3)
    )


def matrix_to_quat(
    matrix: Sequence[Sequence[float]],
) -> Tuple[float, float, float, float]:
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2][1] - matrix[1][2]) / scale
        y = (matrix[0][2] - matrix[2][0]) / scale
        z = (matrix[1][0] - matrix[0][1]) / scale
    elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
        w = (matrix[2][1] - matrix[1][2]) / scale
        x = 0.25 * scale
        y = (matrix[0][1] + matrix[1][0]) / scale
        z = (matrix[0][2] + matrix[2][0]) / scale
    elif matrix[1][1] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
        w = (matrix[0][2] - matrix[2][0]) / scale
        x = (matrix[0][1] + matrix[1][0]) / scale
        y = 0.25 * scale
        z = (matrix[1][2] + matrix[2][1]) / scale
    else:
        scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
        w = (matrix[1][0] - matrix[0][1]) / scale
        x = (matrix[0][2] + matrix[2][0]) / scale
        y = (matrix[1][2] + matrix[2][1]) / scale
        z = 0.25 * scale
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / norm, x / norm, y / norm, z / norm)


def _normalized_vector(vector: Sequence[float]) -> Tuple[float, float, float]:
    norm = math.sqrt(sum(component * component for component in vector))
    if norm == 0.0:
        return (0.0, 1.0, 0.0)
    return tuple(component / norm for component in vector)

def vec_to_str(v):
    return " ".join(str(x) for x in v)
