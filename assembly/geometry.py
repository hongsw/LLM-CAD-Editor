"""Check a declared interface against the solid that is supposed to implement it.

`assembly/mates.py` decides whether two *declarations* agree. It says so itself, and a test
pins it: an interface claiming `d=8` on a face that is really 7.9 mm across passes every
check there. That gap is the reason a passing mate cannot certify an assembly.

This module closes it from the other side. It measures the feature an interface points at
and compares the measurement with what the interface claims, so a declaration that lies
about its own geometry is caught before any mating question is asked.

Two things are deliberately kept apart:

- `MeasurementError` — the geometry could not be measured (no such feature, or several
  candidates). Nothing was decided.
- `DeclarationMismatch` — the geometry was measured and disagrees with the declaration.

Folding them together would let "we could not look" be recorded as "we looked and it was
fine", which is the same mistake `verify/repair.py` keeps stages_run separate to avoid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from assembly.mates import Interface
from verify.rules import is_bore

# Kinds that name a shaft — an outward-facing cylindrical surface.
MALE_KINDS = frozenset({"male_thread", "spigot"})
# Kinds that name a hole — an inward-facing one.
FEMALE_KINDS = frozenset({"female_thread", "clearance_hole", "bore"})


class MeasurementError(Exception):
    """The geometry could not be measured, so nothing was decided about it."""


class DeclarationMismatch(Exception):
    """The geometry was measured and does not match what the interface declares."""


@dataclass(frozen=True)
class Measurement:
    """What the solid actually is, as distinct from what a declaration says it is."""

    diameter: float
    length: float
    face_count: int


def _cylindrical(solid: Any, *, hole: bool) -> list[Any]:
    faces = [f for f in solid.Faces if type(f.Surface).__name__ == "Cylinder"]
    return [f for f in faces if is_bore(f) is hole]


def measure(solid: Any, kind: str) -> Measurement:
    """Measure the cylindrical feature `kind` names, on this solid.

    A shaft is an outward-facing cylinder, a hole an inward-facing one — the same test
    `verify/rules.py` uses, so a rod's outer wall is never mistaken for a bore.
    """
    if kind in MALE_KINDS:
        candidates = _cylindrical(solid, hole=False)
        what = "shaft"
    elif kind in FEMALE_KINDS:
        candidates = _cylindrical(solid, hole=True)
        what = "hole"
    else:
        raise MeasurementError(f"{kind} does not name a cylindrical feature")

    if not candidates:
        raise MeasurementError(f"this solid has no {what} to measure for a {kind} interface")
    if len(candidates) > 1:
        raise MeasurementError(
            f"this solid has {len(candidates)} candidate {what}s; the interface does not say which. "
            "Measuring one of them arbitrarily would make the result depend on face order."
        )

    face = candidates[0]
    box = face.BoundBox
    axis = face.Surface.Axis
    span = abs(box.XLength * axis.x) + abs(box.YLength * axis.y) + abs(box.ZLength * axis.z)
    return Measurement(diameter=2 * face.Surface.Radius, length=span, face_count=len(solid.Faces))


def declared_diameter(interface: Interface) -> float:
    """What the interface claims its diameter is."""
    if interface.thread is not None:
        return interface.thread.d
    if interface.d is not None:
        return interface.d
    raise MeasurementError(f"{interface.name} declares no diameter to check against")


def check_declaration(interface: Interface, solid: Any, *, tolerance: float = 0.001) -> Measurement:
    """Confirm the solid implements what the interface says about it.

    The tolerance is a manufacturing-free comparison of nominal figures, not a fit
    allowance: the declaration and the model should agree exactly, and a default of a
    micron only absorbs float noise. Real thread clearance lives in the tolerance class,
    which `mates.check_threaded` reads.
    """
    claimed = declared_diameter(interface)
    measured = measure(solid, interface.kind)
    if abs(measured.diameter - claimed) > tolerance:
        raise DeclarationMismatch(
            f"{interface.name} declares {claimed:g} mm but the solid measures "
            f"{measured.diameter:.4f} mm — the declaration does not describe this part"
        )
    return measured


def feature_axis(solid: Any, kind: str) -> tuple[Any, Any]:
    """The (point, direction) of the cylindrical feature `kind` names."""
    if kind in MALE_KINDS:
        candidates = _cylindrical(solid, hole=False)
    elif kind in FEMALE_KINDS:
        candidates = _cylindrical(solid, hole=True)
    else:
        raise MeasurementError(f"{kind} does not name a cylindrical feature")
    if len(candidates) != 1:
        raise MeasurementError(f"expected exactly one {kind} feature, found {len(candidates)}")
    surface = candidates[0].Surface
    return surface.Center, surface.Axis


def coaxial_offset(a: Any, a_kind: str, b: Any, b_kind: str) -> float:
    """Distance between two features' axes, measured perpendicular to them.

    Interference alone cannot tell a seated fastener from one lying beside the joint: a part
    that misses everything overlaps nothing, so zero interference is not evidence of
    assembly. This is the positive check that says the two features share a line.
    """
    a_point, a_dir = feature_axis(a, a_kind)
    b_point, b_dir = feature_axis(b, b_kind)
    if a_dir.cross(b_dir).Length > 1e-6:
        raise DeclarationMismatch("the two features are not even parallel; they cannot be coaxial")
    between = b_point - a_point
    along = a_dir * between.dot(a_dir)
    return (between - along).Length


def check_coaxial(
    a: Any, a_kind: str, b: Any, b_kind: str, *, names: tuple[str, str], tolerance: float = 1e-6
) -> float:
    """A fastener and the hole it goes through must share an axis."""
    offset = coaxial_offset(a, a_kind, b, b_kind)
    if offset > tolerance:
        raise DeclarationMismatch(
            f"{names[0]} and {names[1]} are {offset:.4f} mm out of line; the fastener is not seated"
        )
    return offset


def seat_on_axis(part: Any, kind: str, x: float, y: float, z: float) -> Any:
    """Place a part by its interface feature rather than by wherever it was modelled.

    A shank drawn about the origin and a nut drawn from a corner need different offsets to
    reach the same joint axis. Translating both by the same vector puts one of them beside
    the joint, which nothing detects if the only check is interference.
    """
    centre, _ = feature_axis(part, kind)
    placed = part.copy()
    placed.translate(_vector_like(centre, x - centre.x, y - centre.y, z))
    return placed


def _vector_like(sample: Any, x: float, y: float, z: float) -> Any:
    """Build a vector of the same type as `sample`, without importing FreeCAD here."""
    return type(sample)(x, y, z)


def axial_engagement(
    male: Any, female: Any, *, male_kind: str = "male_thread", female_kind: str = "female_thread"
) -> float:
    """How much of the two features actually overlap along their shared axis.

    `mates.check_threaded` reads the engagement a declaration *claims*. This measures the
    engagement the placement *achieves*, and the two are independent: a bolt can satisfy
    `check_grip` on length alone and still be positioned so only a couple of millimetres
    reach the nut.
    """
    _, direction = feature_axis(male, male_kind)
    spans = []
    for solid, kind in ((male, male_kind), (female, female_kind)):
        centre, _ = feature_axis(solid, kind)
        del centre
        faces = _cylindrical(solid, hole=kind in FEMALE_KINDS)
        reach = [vertex.Point.dot(direction) for vertex in faces[0].Vertexes]
        spans.append((min(reach), max(reach)))
    (male_low, male_high), (female_low, female_high) = spans
    return max(0.0, min(male_high, female_high) - max(male_low, female_low))


def check_engagement(
    male: Any,
    female: Any,
    required: float,
    *,
    names: tuple[str, str],
    male_kind: str = "male_thread",
    female_kind: str = "female_thread",
) -> float:
    """The placed parts must engage over at least the length the declaration promised."""
    achieved = axial_engagement(male, female, male_kind=male_kind, female_kind=female_kind)
    if achieved + 1e-6 < required:
        raise DeclarationMismatch(
            f"{names[0]} and {names[1]} engage over {achieved:.3f} mm, short of the "
            f"{required:g} mm the declaration promises — the parts are placed too far apart"
        )
    return achieved


def interference(a: Any, b: Any) -> float:
    """Volume the two placed solids share. Zero means they can occupy the same assembly."""
    try:
        return a.common(b).Volume
    except Exception as exc:
        raise MeasurementError(f"the kernel could not intersect these solids: {exc}") from exc


def check_no_interference(a: Any, b: Any, *, names: tuple[str, str], tolerance: float = 1e-6) -> float:
    """Two parts in an assembly must not want the same material.

    This is the geometric half of assembly checking, and it is the half `mates.py` cannot
    do: two interfaces can agree perfectly on paper and still describe parts that collide
    once placed.
    """
    shared = interference(a, b)
    if shared > tolerance:
        raise DeclarationMismatch(
            f"{names[0]} and {names[1]} overlap by {shared:.4f} mm³; they cannot both be there"
        )
    return shared
