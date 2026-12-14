"""Building blocks of head-to-head contest tasks (``walking_cube``).

In a contest two creatures start on opposite sides of a cube in one simulation
(``evc3d.match``) and compete for control of it, as in Sims, "Evolving 3D
Morphology and Behavior by Competition" (1994). A creature's fitness is its
mean score over several matches against different opponents of the same
generation (``evc3d.competition``).

A match reports each creature's metrics; the task's fitness callback scores one
creature against its opponent. This module holds what contest tasks share: the
config fields and their rules (``ContestConfig``, combined with the task's
config base), the relative score of Sims's paper, and the result fields. Each
task module keeps its own fitness expression.
"""

from __future__ import annotations

from dataclasses import dataclass

from .shared import ResultField

DEFAULT_OPPONENTS = 3


@dataclass(frozen=True)
class ContestConfig:
    """Config fields of a contest task; list it before the task's config base.

    ``class MyContestConfig(ContestConfig, WalkingConfig)`` keeps the base's
    fields first and adds these after them.
    """

    # The cube, centered between the creatures: edge length (m) and density
    # (kg/m^3). The default weighs about 13 kg, light enough to push.
    cube_size: float = 0.4
    cube_density: float = 200.0
    # Each creature, after relaxing under gravity far away, starts at rest with
    # its part nearest the cube this far (m) from the cube's near face,
    # whatever its shape (Sims's "starting zones"), so it cannot win by
    # sprawling or falling onto the cube.
    start_gap: float = 2.5
    # A creature touching the cube from the side opposite its center of mass
    # (it is wrapped around the cube) has its distance to the cube multiplied
    # by this factor, so it scores better than a creature that only touches it.
    control_distance_factor: float = 0.5
    # Matches end early once nothing has moved faster than idle_speed (m/s or
    # rad/s) for idle_stop_seconds. 0 seconds turns it off.
    idle_stop_seconds: float = 1.0
    idle_speed: float = 0.01
    # Before a match both creatures relax under gravity until each rests on the
    # floor with its root moving no faster than rest_speed (m/s), for at most
    # max_settle_seconds; one that is still airborne or moving then fails. This stops
    # creatures from starting a match airborne or full of stored energy, e.g.
    # thrown up by overlapping parts that push each other apart.
    rest_speed: float = 0.1
    max_settle_seconds: float = 6.0
    # A creature that ends the relaxation farther than this (m, horizontally)
    # from where it was placed fails: it was thrown, not relaxed.
    max_settle_drift: float = 1.0
    # Matches each creature plays per generation, each against a different
    # opponent of the same generation (``evc3d.competition``).
    opponents: int = DEFAULT_OPPONENTS
    # Seed of the pairing; ``evc3d evolve`` derives it for every generation.
    pairing_seed: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cube_size <= 0.0 or self.cube_density <= 0.0:
            raise ValueError("cube_size and cube_density must be greater than zero")
        if self.start_gap < 0.0:
            raise ValueError("start_gap must be non-negative")
        if not 0.0 < self.control_distance_factor <= 1.0:
            raise ValueError("control_distance_factor must be in (0, 1]")
        if self.idle_stop_seconds < 0.0 or self.idle_speed < 0.0:
            raise ValueError("idle_stop_seconds and idle_speed must be non-negative")
        if self.rest_speed <= 0.0:
            raise ValueError("rest_speed must be greater than zero")
        if self.max_settle_drift <= 0.0:
            raise ValueError("max_settle_drift must be greater than zero")
        if self.max_settle_seconds < self.settle_seconds:
            raise ValueError("max_settle_seconds must be at least settle_seconds")
        if isinstance(self.opponents, bool) or not isinstance(self.opponents, int):
            raise ValueError("opponents must be an integer")
        if self.opponents < 1:
            raise ValueError("opponents must be at least 1")


def relative_score(own_distance: float, opponent_distance: float) -> float:
    """Sims's relative score: ``1 + (d_opponent - d_own) / (d_own + d_opponent)``.

    From 0 (lost by the widest margin) to 2, with 1 for a tie; the two
    creatures of a match always score 2 together. Being near the cube and
    keeping the opponent away both raise it.
    """
    total = own_distance + opponent_distance
    if total <= 0.0:
        return 1.0
    return 1.0 + (opponent_distance - own_distance) / total


# Printed by evc3d evaluate after each contest task's own fields.
CONTEST_RESULT_FIELDS = (
    ResultField("Match score", "match_score"),
    ResultField("Cube distance", "cube_distance"),
    ResultField("Opponent cube distance", "opponent_cube_distance"),
    ResultField("Touching cube", "cube_contact", ".3f"),
    ResultField("Controlling cube", "cube_control", ".3f"),
)
