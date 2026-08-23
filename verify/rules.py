"""
Dimension-rule verification — stage 2 of the four-stage loop.

Automatically measures:
- hole-center to boundary minimum distance
- min wall thickness
- instruction value vs. measured result consistency

Design requirement: the two failure classes from prior work (boundary-crossing
half-circle holes, pipe-joint gaps) must all be caught by this stage.
Thresholds are in config/default.yaml.

Measured with kernel geometry rather than a mesh: `distToShape` gives the true minimum
distance between two faces, so a 2.0 mm threshold means 2.0 mm rather than whatever a
tessellation happened to round it to.

One subtlety worth stating, because it is easy to get wrong and quietly useless: a bore
touches the faces it opens onto, so the distance from a bore to "any other face" is always
zero. Boundary clearance is measured only against faces whose normal is perpendicular to
the bore's own axis — the walls the hole could actually break out of.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# A face counts as parallel to the bore axis when its normal is this close to perpendicular.
_PERPENDICULAR = 0.001


@dataclass
class RuleResult:
    ok: bool
    violations: list[str] = field(default_factory=list)
    measurements: dict[str, float] = field(default_factory=dict)


def _is_cylindrical(face: Any) -> bool:
    return type(face.Surface).__name__ == "Cylinder"


def _midpoint(face: Any):
    u_min, u_max, v_min, v_max = face.ParameterRange
    return (u_min + u_max) / 2, (v_min + v_max) / 2


def is_bore(face: Any) -> bool:
    """A cylindrical face whose surface faces its own axis, i.e. a hole rather than a shaft.

    Without this the outer wall of a round part would be measured as if it were a hole.
    """
    if not _is_cylindrical(face):
        return False
    u, v = _midpoint(face)
    point, normal = face.valueAt(u, v), face.normalAt(u, v)
    centre, axis = face.Surface.Center, face.Surface.Axis
    radial = point - (centre + axis * (point - centre).dot(axis))
    return normal.dot(radial) < 0


def bores(solid: Any) -> list[Any]:
    return [face for face in solid.Faces if is_bore(face)]


def _walls_along(solid: Any, axis: Any, bore_faces: list[Any]) -> list[Any]:
    """Faces a hole with this axis could break out through: those running parallel to it.

    Identity is compared by hashCode, not `in`: FreeCAD's Face equality does not identify
    the same face, so a bore would be measured against itself and every clearance would
    come out as zero.
    """
    excluded = {face.hashCode() for face in bore_faces}
    walls = []
    for face in solid.Faces:
        if face.hashCode() in excluded:
            continue
        u, v = _midpoint(face)
        if abs(face.normalAt(u, v).dot(axis)) < _PERPENDICULAR:
            walls.append(face)
    return walls


def min_hole_edge_distance(solid: Any) -> float | None:
    """Smallest gap between any bore and a wall it could break out of. None if no bores."""
    bore_faces = bores(solid)
    if not bore_faces:
        return None
    distances = []
    for bore in bore_faces:
        walls = _walls_along(solid, bore.Surface.Axis, bore_faces)
        distances.extend(bore.distToShape(wall)[0] for wall in walls)
    return min(distances) if distances else None


def min_wall_thickness(solid: Any) -> float | None:
    """Smallest gap between two distinct bores. None if there are fewer than two."""
    bore_faces = bores(solid)
    if len(bore_faces) < 2:
        return None
    return min(
        bore_faces[i].distToShape(bore_faces[j])[0]
        for i in range(len(bore_faces))
        for j in range(i + 1, len(bore_faces))
    )


def check(solid: Any, instruction: dict, cfg: dict) -> RuleResult:
    """Measure the solid against the thresholds in `cfg["verify"]["rules"]`.

    `instruction` may carry `expected_volume` and/or `expected_bbox` ([x, y, z] extents);
    both are compared against `dim_tolerance_mm`. A deliberately small vocabulary — an
    expectation the caller cannot state precisely is better left unstated than approximated.
    """
    rules = cfg.get("verify", {}).get("rules", {})
    min_edge = float(rules.get("min_hole_edge_dist_mm", 0.0))
    min_wall = float(rules.get("min_wall_thickness_mm", 0.0))
    tolerance = float(rules.get("dim_tolerance_mm", 0.0))

    violations: list[str] = []
    measurements: dict[str, float] = {}

    edge_distance = min_hole_edge_distance(solid)
    if edge_distance is not None:
        measurements["hole_edge_dist_mm"] = edge_distance
        if edge_distance < min_edge:
            violations.append(
                f"a hole comes within {edge_distance:.3f} mm of a wall; the minimum is {min_edge:g} mm"
            )

    wall = min_wall_thickness(solid)
    if wall is not None:
        measurements["wall_thickness_mm"] = wall
        if wall < min_wall:
            violations.append(f"the wall between two holes is {wall:.3f} mm; the minimum is {min_wall:g} mm")

    expected_volume = instruction.get("expected_volume")
    if expected_volume is not None:
        measurements["volume"] = solid.Volume
        # A volume tolerance in mm has to be read as a length: compare the cube roots, so
        # "within 0.05 mm" means the same thing on a small part and a large one.
        delta = abs(solid.Volume ** (1 / 3) - float(expected_volume) ** (1 / 3))
        if delta > tolerance:
            violations.append(
                f"volume {solid.Volume:.3f} differs from the instructed {float(expected_volume):.3f} "
                f"by {delta:.4f} mm of edge length, over the {tolerance:g} mm tolerance"
            )

    expected_bbox = instruction.get("expected_bbox")
    if expected_bbox is not None:
        box = solid.BoundBox
        actual = (box.XLength, box.YLength, box.ZLength)
        for axis, got, want in zip("xyz", actual, expected_bbox, strict=True):
            measurements[f"bbox_{axis}"] = got
            if abs(got - float(want)) > tolerance:
                violations.append(
                    f"{axis} extent {got:.3f} mm differs from the instructed {float(want):.3f} mm "
                    f"by more than the {tolerance:g} mm tolerance"
                )

    return RuleResult(ok=not violations, violations=violations, measurements=measurements)
