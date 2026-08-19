"""Resolve a derived role (`body.face_top`) to the sub-shape it names (grammar.md §5).

This is where the project's central claim meets the kernel. `grammar.md` §1.1 says geometry
is named by stable symbolic references rather than coordinates or indices — but a name only
buys stability if resolving it is a *geometric query* rather than a lookup of `Face 3`. So
`face_top` is defined as "the planar face whose normal points along the build direction and
which lies furthest along it": a description that still selects the right face after the
feature's parameters change, which an index does not.

Ambiguity is an error, not a coin flip. If a description matches more than one candidate the
resolver raises instead of picking, because silently choosing one is the Topological Naming
Problem wearing a different hat.

This module deliberately imports nothing from FreeCAD: it only calls methods on shapes handed
to it. That keeps it clear of the import-order hazard recorded in CLAUDE.md.
"""

from __future__ import annotations

from typing import Any

# A face counts as facing along the build direction when its normal is this close to it.
# Loose enough for tessellation and float error, tight enough to exclude a 45-degree chamfer.
_ALIGNED = 0.999
# Two candidates within this distance along the direction are treated as tied, not ordered.
_TIE_MM = 1e-6

FACE_ROLES = {"face_top", "face_bottom", "wall", "floor"}
EDGE_ROLES = {"edge_top", "edge_bottom"}
RESOLVABLE = FACE_ROLES | EDGE_ROLES | {"axis"}


class RoleError(Exception):
    """A derived role cannot be resolved to geometry, or names more than one candidate.

    `dsl/compiler.py` re-raises this as `CompileError` so the per-layer error contract the
    metrics depend on stays as it is. Split it out here if role failures ever need to be
    counted separately.
    """


def _is_planar(face: Any) -> bool:
    return type(face.Surface).__name__ == "Plane"


def face_normal(face: Any) -> Any:
    """Outward normal at the middle of a face."""
    u_min, u_max, v_min, v_max = face.ParameterRange
    return face.normalAt((u_min + u_max) / 2, (v_min + v_max) / 2)


def _normal(face: Any) -> Any:
    u_min, u_max, v_min, v_max = face.ParameterRange
    return face.normalAt((u_min + u_max) / 2, (v_min + v_max) / 2)


def _extreme_face(shape: Any, direction: Any, *, along: bool, role: str) -> Any:
    """The planar face facing `direction` (or against it) that lies furthest that way."""
    sign = 1.0 if along else -1.0
    candidates = [
        face for face in shape.Faces if _is_planar(face) and _normal(face).dot(direction) * sign > _ALIGNED
    ]
    if not candidates:
        raise RoleError(
            f"{role} does not exist on this feature: no planar face points "
            f"{'along' if along else 'against'} the build direction"
        )

    def reach(face: Any) -> float:
        return face.CenterOfMass.dot(direction) * sign

    best = max(candidates, key=reach)
    tied = [face for face in candidates if abs(reach(face) - reach(best)) <= _TIE_MM]
    if len(tied) > 1:
        raise RoleError(
            f"{role} is ambiguous: {len(tied)} coplanar faces are equally far "
            f"{'along' if along else 'against'} the build direction"
        )
    return best


def resolve_face(shape: Any, direction: Any, role: str) -> Any:
    """Resolve a face role to a single face, or `wall` to the list of remaining faces."""
    if role == "face_top":
        return _extreme_face(shape, direction, along=True, role=role)
    if role == "face_bottom":
        return _extreme_face(shape, direction, along=False, role=role)
    if role == "wall":
        top = _extreme_face(shape, direction, along=True, role="face_top")
        bottom = _extreme_face(shape, direction, along=False, role="face_bottom")
        ends = {top.hashCode(), bottom.hashCode()}
        walls = [face for face in shape.Faces if face.hashCode() not in ends]
        if not walls:
            raise RoleError("wall does not exist on this feature: it has no faces besides its ends")
        return walls
    raise RoleError(f"not a face role: {role}")


def resolve_edges(shape: Any, direction: Any, role: str) -> list[Any]:
    """`edge_top` / `edge_bottom` are the edges bounding the corresponding face."""
    if role not in EDGE_ROLES:
        raise RoleError(f"not an edge role: {role}")
    face = resolve_face(shape, direction, "face_top" if role == "edge_top" else "face_bottom")
    if not face.Edges:
        raise RoleError(f"{role} does not exist: the corresponding face has no edges")
    return list(face.Edges)


def resolve(shape: Any, direction: Any, role: str) -> Any:
    """Resolve any role of `grammar.md` §5 except `axis`, which the backend records directly."""
    if role in EDGE_ROLES:
        return resolve_edges(shape, direction, role)
    if role in FACE_ROLES:
        if role == "floor":
            # `floor` is exposed by pocket/groove (grammar.md §5), which the kernel backend
            # does not build yet. Fail by name rather than silently returning something else.
            raise RoleError(
                "floor is only exposed by pocket/groove, which the kernel backend cannot build yet"
            )
        return resolve_face(shape, direction, role)
    raise RoleError(f"unknown role: {role} (grammar.md §5 defines {', '.join(sorted(RESOLVABLE))})")


def anchor_point(shape: Any, direction: Any, role: str) -> Any:
    """A single point standing for a role, for use where a position is needed."""
    resolved = resolve(shape, direction, role)
    if isinstance(resolved, list):
        raise RoleError(f"{role} names {len(resolved)} sub-shapes, so it has no single anchor point")
    return resolved.CenterOfMass
