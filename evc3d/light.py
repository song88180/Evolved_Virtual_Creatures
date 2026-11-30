"""Light sensing by eye body parts (MuJoCo-free math).

A light-seeking task puts a point light source (the ``light_source`` site) in
the world. Every eye part (``NodeGene.part == "eye"``) senses it with three
signals, all measured in the eye's own body frame:

* ``light``: intensity ``1 / (1 + (d / LIGHT_REFERENCE_DISTANCE)^2)``, in (0, 1]
* ``lightaz``: azimuth of the light around the eye's +X ("forward") axis,
  ``atan2(u_y, u_x) / pi``, in [-1, 1]
* ``lightel``: elevation of the light, ``asin(u_z) / (pi / 2)``, in [-1, 1]

``u`` is the unit direction from the eye to the light. The eye is a ball, so it
senses in every direction, and nothing blocks the light. The azimuth jumps from
+1 to -1 directly behind the eye.

Mirrored parts keep a proper rotation by flipping their local Z axis (see
``phenotype._reflect_rotation_matrix``). Multiplying the elevation by the eye's
reflection determinant undoes that flip, so a mirrored eye reports the mirror
image of what the original eye reports for a mirrored light.
"""

from __future__ import annotations

import math
from typing import Sequence

LIGHT_SOURCE_SITE = "light_source"
LIGHT_REFERENCE_DISTANCE = 1.0  # m; intensity is 0.5 at this distance
# Closer than this, the direction is undefined: both angles read 0.
LIGHT_MIN_DIRECTION_DISTANCE = 1e-6
LIGHT_CHANNELS = ("light", "lightaz", "lightel")
LIGHT_SIGNALS_PER_EYE = len(LIGHT_CHANNELS)


def eye_reading(
    eye_position: Sequence[float],
    eye_rotation: Sequence[Sequence[float]],
    source_position: Sequence[float],
    reflection_determinant: float = 1.0,
) -> tuple[float, float, float]:
    """Return ``(light, lightaz, lightel)`` for one eye.

    ``eye_rotation`` is the eye body's world rotation matrix (columns are its
    local axes in world coordinates), as MuJoCo's ``xmat`` reshaped to 3x3.
    """
    offset = [float(s) - float(e) for s, e in zip(source_position, eye_position)]
    distance = math.sqrt(sum(component * component for component in offset))
    intensity = 1.0 / (1.0 + (distance / LIGHT_REFERENCE_DISTANCE) ** 2)
    if distance < LIGHT_MIN_DIRECTION_DISTANCE:
        return intensity, 0.0, 0.0
    # Local direction: R^T * offset / distance.
    local = [
        sum(float(eye_rotation[row][axis]) * offset[row] for row in range(3)) / distance
        for axis in range(3)
    ]
    azimuth = math.atan2(local[1], local[0]) / math.pi
    elevation_sine = max(-1.0, min(1.0, local[2] * reflection_determinant))
    elevation = math.asin(elevation_sine) / (math.pi / 2.0)
    return intensity, azimuth, elevation
