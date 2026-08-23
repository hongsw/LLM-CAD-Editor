"""Execute DSL AST programs through a pluggable CAD backend."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol

from .ast import OpCall, Program, Quantity, Ref
from .registry import LITERAL_ROOTS, ReferenceError, ReferenceRegistry, iter_refs
from .roles import RoleError, resolve_edges, resolve_face
from .roles import face_normal as _face_normal


class CompileError(Exception):
    """Parsing succeeded, but symbolic or kernel execution failed."""


# Local (x, y) axes of each sketch plane named in grammar.md §5; the normal is x cross y.
_PLANE_AXES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "XY": ((1, 0, 0), (0, 1, 0)),
    "XZ": ((1, 0, 0), (0, 0, 1)),
    "YZ": ((0, 1, 0), (0, 0, 1)),
}


class Backend(Protocol):
    def reset(self) -> None: ...
    def close(self) -> None: ...
    def feature(self, name: str, op: str, args: dict[str, Any]) -> Any: ...
    def edit(self, target: str, field_name: str, value: Any) -> None: ...
    def replace(self, target: str, op: str, args: dict[str, Any]) -> Any: ...
    def finish(self) -> Any: ...


@dataclass
class SymbolicFeature:
    name: str
    op: str
    args: dict[str, Any]


@dataclass
class SymbolicModel:
    features: dict[str, SymbolicFeature] = field(default_factory=dict)
    operations: list[str] = field(default_factory=list)


class SymbolicBackend:
    """Deterministic no-kernel backend for CI and reference evaluation."""

    def __init__(self) -> None:
        self.model = SymbolicModel()

    def reset(self) -> None:
        """Drop all state, so one backend can compile successive programs independently."""
        self.model = SymbolicModel()

    def close(self) -> None:
        """No kernel resources to release; present so the Backend protocol is uniform."""

    def feature(self, name: str, op: str, args: dict[str, Any]) -> SymbolicFeature:
        feature = SymbolicFeature(name, op, deepcopy(args))
        self.model.features[name] = feature
        self.model.operations.append(f"{name}={op}")
        return feature

    def edit(self, target: str, field_name: str, value: Any) -> None:
        if target not in self.model.features:
            raise CompileError(f"edit target does not exist: {target}")
        self.model.features[target].args[field_name] = deepcopy(value)
        self.model.operations.append(f"edit:{target}.{field_name}")

    def replace(self, target: str, op: str, args: dict[str, Any]) -> SymbolicFeature:
        if target not in self.model.features:
            raise CompileError(f"replace target does not exist: {target}")
        feature = SymbolicFeature(target, op, deepcopy(args))
        self.model.features[target] = feature
        self.model.operations.append(f"replace:{target}={op}")
        return feature

    def finish(self) -> SymbolicModel:
        return self.model


class FreeCADBackend:
    """Headless FreeCAD Part adapter; imports FreeCAD only when selected."""

    def __init__(self) -> None:
        try:
            # Order is load-bearing: Part.so links against the App layer FreeCAD sets
            # up, and importing Part first segfaults rather than raising.
            import FreeCAD  # type: ignore
            import Part  # type: ignore
        except ImportError as exc:
            raise CompileError(
                "FreeCAD Python modules are unavailable; install FreeCAD or pass "
                "SymbolicBackend() for syntax/reference evaluation"
            ) from exc
        self.FreeCAD, self.Part = FreeCAD, Part
        self.doc = FreeCAD.newDocument("LLMCAD")
        self.objects: dict[str, Any] = {}
        # feature name -> (point on its axis, unit direction), so `<feature>.axis`
        # can be resolved as a sketch anchor (grammar.md §5).
        self.axes: dict[str, tuple[Any, Any]] = {}
        # Material-removal features. Kept out of `self.objects` because finish() fuses what
        # is in there, and fusing a pocket would put back the material it removed.
        self.voids: dict[str, tuple[Any, str]] = {}
        # Every constructive statement, in source order. `edit` and `replace` change a
        # record and replay the whole list, which is what lets a parameter change flow
        # through to everything downstream (grammar.md §4.1, §6).
        self.history: list[dict[str, Any]] = []
        # Pattern/mirror instances, so `p1[n]` can name one (grammar.md §2, §8).
        self.instances: dict[str, list[str]] = {}
        # Features that reshape an existing body without producing geometry of their own
        # (grammar.md §5: fillet/chamfer expose no new roles). Name -> the body they altered.
        self.modifiers: dict[str, str] = {}

    def _clear_geometry(self) -> None:
        """Drop every built shape, keeping the history that says how to build them again."""
        if self.doc is None:
            raise CompileError("this FreeCADBackend has been closed")
        for name in list(self.objects):
            obj = self.objects.pop(name)
            if hasattr(obj, "Shape"):
                self.doc.removeObject(obj.Name)
        self.axes.clear()
        self.voids.clear()
        self.modifiers.clear()
        self.instances.clear()

    def reset(self) -> None:
        """Drop all state, so one backend can compile successive programs independently.

        Without this, `self.objects` outlives a `compile_program` call while the
        registry does not, so a later program could return an earlier program's
        solid and leave superseded objects orphaned in the document.
        """
        self._clear_geometry()
        self.history.clear()

    def close(self) -> None:
        """Release the FreeCAD document. Idempotent.

        Shapes already returned stay valid — OCCT reference-counts them — so a
        caller can keep the compiled solid after the backend is gone. Without
        this, every backend leaked a document for the life of the process, and
        `newDocument` scans the open-document list to uniquify names, so backend
        construction slowed as the leak grew.
        """
        if self.doc is not None:
            self.FreeCAD.closeDocument(self.doc.Name)
            self.doc = None
        self.objects.clear()
        self.axes.clear()
        self.voids.clear()
        self.modifiers.clear()
        self.instances.clear()
        self.history.clear()

    def __enter__(self) -> FreeCADBackend:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @staticmethod
    def _number(value: Any) -> float:
        if isinstance(value, Quantity):
            return value.value
        if isinstance(value, (int, float)):
            return float(value)
        raise CompileError(f"expected numeric quantity, got {value!r}")

    def _positive(self, value: Any, what: str) -> float:
        """A dimension the kernel can actually build.

        `Part.makeBox` rejects non-positive sides, but `Part.makeCylinder` accepts
        them and returns a degenerate or inside-out solid whose `.Volume` then raises
        a raw kernel error outside the compiler's error channel. Check both here so
        the two profile branches fail the same way.
        """
        number = self._number(value)
        if number <= 0:
            raise CompileError(f"{what} must be positive, got {number:g}")
        return number

    def _plane_frame(self, plane: Any) -> Any:
        """Rotation taking the sketch's local frame to world (grammar.md §4.1 `plane`)."""
        name = plane.path[0] if isinstance(plane, Ref) and plane.path else "XY"
        try:
            local_x, local_y = _PLANE_AXES[name]
        except KeyError:
            raise CompileError(
                f"unknown sketch plane: {name} (expected one of {', '.join(sorted(_PLANE_AXES))})"
            ) from None
        Vector, Rotation = self.FreeCAD.Vector, self.FreeCAD.Rotation
        return Rotation(Vector(*local_x), Vector(*local_y), Vector(0, 0, 0), "ZXY")

    def _resolve_anchor(self, value: Any, normal: Any) -> Any:
        """Resolve a sketch `center=` to a world point on the sketch plane through the origin."""
        Vector = self.FreeCAD.Vector
        if value is None:
            return Vector(0, 0, 0)
        if isinstance(value, Ref):
            root = value.path[0]
            if root == "origin" and len(value.path) == 1:
                return Vector(0, 0, 0)
            if len(value.path) == 2 and value.path[1] == "axis":
                if root not in self.axes:
                    raise CompileError(f"cannot anchor on the axis of an unbuilt feature: {value}")
                base, direction = self.axes[root]
                # The anchor is where that axis meets the sketch plane (which passes
                # through the world origin with the given normal).
                denominator = direction.dot(normal)
                if abs(denominator) < 1e-9:
                    raise CompileError(f"axis {value} is parallel to the sketch plane; no anchor point")
                return base - direction * (base.dot(normal) / denominator)
            raise CompileError(
                f"sketch anchor {value} must be `origin` or `<feature>.axis`; a face or edge "
                "role has no single point on the sketch plane, and using its centre would move "
                "the profile off the plane the sketch declared"
            )
        raise CompileError(f"expected a sketch anchor reference, got {value!r}")

    def _extrusion_direction(self, args: dict[str, Any], normal: Any) -> Any:
        """`dir` overrides the plane normal, but only along the same axis (grammar.md §4.1)."""
        given = args.get("dir")
        if given is None:
            return normal
        if not isinstance(given, Ref) or not given.path:
            raise CompileError(f"expected an axis reference for dir, got {given!r}")
        try:
            local_x, local_y = _PLANE_AXES[given.path[0]]
        except KeyError:
            raise CompileError(f"unknown extrude direction: {given.path[0]}") from None
        Vector = self.FreeCAD.Vector
        candidate = Vector(*local_x).cross(Vector(*local_y))
        if candidate.cross(normal).Length > 1e-9:
            raise CompileError(
                f"oblique extrusion is not supported: dir={given.path[0]} is not parallel to the "
                "sketch plane normal"
            )
        return candidate

    def feature(self, name: str, op: str, args: dict[str, Any]) -> Any:
        record = {"name": name, "op": op, "args": deepcopy(args)}
        self.history.append(record)
        return self._build(record)

    def _build(self, record: dict[str, Any]) -> Any:
        name, op, args = record["name"], record["op"], record["args"]
        if op == "sketch":
            self.objects[name] = deepcopy(args)
            return self.objects[name]
        if op == "extrude":
            profile = args.get("profile")
            sketch = self.objects.get(str(profile)) if isinstance(profile, Ref) else None
            length = self._positive(args.get("length"), "extrude length")
            if not isinstance(sketch, dict):
                raise CompileError(f"extrude profile is not a compiled sketch: {profile}")

            rotation = self._plane_frame(sketch.get("plane"))
            normal = rotation.multVec(self.FreeCAD.Vector(0, 0, 1))
            direction = self._extrusion_direction(args, normal)

            if "circle" in sketch:
                circle = sketch["circle"]
                anchor = self._resolve_anchor(circle.get("center"), normal)
                shape = self.Part.makeCylinder(
                    self._positive(circle.get("r"), "circle r"), length, anchor, direction
                )
            elif "rect" in sketch:
                rect = sketch["rect"]
                anchor = self._resolve_anchor(rect.get("center"), normal)
                # A rect is anchored by its corner, so orientation comes from the sketch
                # frame rather than from `direction` alone.
                shape = self.Part.makeBox(
                    self._positive(rect.get("w"), "rect w"),
                    self._positive(rect.get("h"), "rect h"),
                    length,
                )
                placement = self.FreeCAD.Placement(anchor, rotation)
                if direction.dot(normal) < 0:
                    placement = self.FreeCAD.Placement(
                        anchor, rotation.multiply(self.FreeCAD.Rotation(self.FreeCAD.Vector(1, 0, 0), 180))
                    )
                shape.Placement = placement
            else:
                raise CompileError("FreeCAD backend currently supports circle/rect sketches")

            obj = self.doc.addObject("PartDesign::Feature", name)
            obj.Shape = shape
            self.objects[name] = obj
            self.axes[name] = (obj.Shape.CenterOfMass, direction)
            return obj
        if op == "pocket":
            return self._pocket(name, args)
        if op in {"fillet", "chamfer"}:
            return self._round_edges(name, op, args)
        if op in {"pattern", "mirror"}:
            return self._replicate(name, op, args)
        if op == "revolve":
            return self._revolve(name, args)
        if op == "groove":
            return self._groove(name, args)
        if op == "constraint":
            # grammar.md §4.2: a declaration "read by the verify layer", not geometry. It is
            # recorded in the history like any other statement and builds nothing.
            return None
        raise CompileError(f"FreeCAD backend operation not implemented: {op}")

    def _target_face(self, value: Any):
        """Resolve an `on=<feature>.<role>` argument to (owner name, face)."""
        if not isinstance(value, Ref) or len(value.path) != 2:
            raise CompileError(f"pocket `on` must be a <feature>.<role> reference, got {value!r}")
        owner, role = value.path
        obj = self.objects.get(owner)
        if obj is None or not hasattr(obj, "Shape"):
            raise CompileError(f"pocket target is not a built solid: {owner}")
        if owner not in self.axes:
            raise CompileError(f"no build direction recorded for {owner}")
        _, direction = self.axes[owner]
        try:
            face = resolve_face(obj.Shape, direction, role)
        except RoleError as exc:
            # Re-raised as CompileError so the per-layer error contract stays unchanged.
            raise CompileError(str(exc)) from exc
        if isinstance(face, list):
            raise CompileError(f"pocket `on` names {len(face)} faces; it needs exactly one")
        return owner, face

    def _source_feature(self, value: Any, op: str) -> tuple[str, Any, str | None]:
        """Resolve a `feature=` argument to (key, shape, owner-if-a-void)."""
        if not isinstance(value, Ref) or len(value.path) != 1:
            raise CompileError(f"{op} `feature` must name a whole feature, got {value!r}")
        key = value.path[0]
        if value.index is not None:
            members = self.instances.get(key)
            if members is None:
                raise CompileError(f"{key} is not a pattern, so {key}[{value.index}] names nothing")
            if not 0 <= value.index < len(members):
                raise CompileError(
                    f"{key}[{value.index}] is out of range; {key} has {len(members)} instances"
                )
            key = members[value.index]
        if key in self.voids:
            tool, owner = self.voids[key]
            return key, tool, owner
        obj = self.objects.get(key)
        if obj is None or not hasattr(obj, "Shape"):
            raise CompileError(f"{op} source is not a built feature: {key}")
        return key, obj.Shape, None

    def _placements(self, op: str, args: dict[str, Any], shape: Any) -> list[Any]:
        """The transforms to apply, one per extra instance (instance 0 is the source itself)."""
        Vector = self.FreeCAD.Vector
        if op == "mirror":
            plane = args.get("plane")
            if not isinstance(plane, Ref) or plane.path[0] not in _PLANE_AXES:
                raise CompileError(
                    f"mirror `plane` must be one of {', '.join(sorted(_PLANE_AXES))}, got {plane!r}"
                )
            local_x, local_y = _PLANE_AXES[plane.path[0]]
            normal = Vector(*local_x).cross(Vector(*local_y))
            return [lambda s, n=normal: s.mirror(Vector(0, 0, 0), n)]

        kind = args.get("type")
        if not isinstance(kind, Ref) or kind.path[0] not in {"linear", "circular"}:
            raise CompileError(f"pattern `type` must be linear or circular, got {kind!r}")
        count = int(self._positive(args.get("count"), "pattern count"))
        if count < 2:
            raise CompileError(f"pattern count must be at least 2, got {count}")

        if kind.path[0] == "linear":
            spacing = self._positive(args.get("spacing"), "pattern spacing")
            direction = args.get("dir")
            if direction is None:
                raise CompileError(
                    "a linear pattern needs `dir` to say which way it steps; grammar.md §4.2 does "
                    "not define one, so it must be given explicitly rather than guessed"
                )
            if not isinstance(direction, Ref) or direction.path[0] not in _PLANE_AXES:
                raise CompileError(f"pattern `dir` must name an axis, got {direction!r}")
            local_x, local_y = _PLANE_AXES[direction.path[0]]
            step = Vector(*local_x).cross(Vector(*local_y)) * spacing
            return [_translation(step * i) for i in range(1, count)]

        angle = self._positive(args.get("angle"), "pattern angle")
        axis = args.get("axis")
        if axis is None:
            raise CompileError(
                "a circular pattern needs `axis` to say what it turns about; grammar.md §4.2 does "
                "not define one, so it must be given explicitly rather than guessed"
            )
        if not isinstance(axis, Ref) or len(axis.path) != 2 or axis.path[1] != "axis":
            raise CompileError(f"pattern `axis` must be a <feature>.axis reference, got {axis!r}")
        if axis.path[0] not in self.axes:
            raise CompileError(f"no axis recorded for {axis.path[0]}")
        base, unit = self.axes[axis.path[0]]
        return [_rotation(base, unit, angle * i) for i in range(1, count)]

    def _replicate(self, name: str, op: str, args: dict[str, Any]) -> Any:
        """pattern / mirror: repeat a feature (grammar.md §4.2)."""
        key, source, owner = self._source_feature(args.get("feature"), op)
        copies = []
        for place in self._placements(op, args, source):
            copy = place(source.copy())
            if (copy.CenterOfMass - source.CenterOfMass).Length < 1e-6:
                raise CompileError(
                    f"{op} of {key} produces an instance on top of the original; check the "
                    f"{'plane' if op == 'mirror' else 'axis or direction'} it is given"
                )
            copies.append(copy)

        members = [key]
        for index, copy in enumerate(copies, start=1):
            member = f"{name}#{index}"
            if owner is None:
                obj = self.doc.addObject("PartDesign::Feature", member)
                obj.Shape = copy
                self.objects[member] = obj
                self.axes[member] = (copy.CenterOfMass, self.axes[key][1])
            else:
                target = self.objects[owner]
                cut = target.Shape.cut(copy)
                if cut.ShapeType == "Compound" and len(cut.Solids) == 1:
                    cut = cut.Solids[0]
                if cut.Volume >= target.Shape.Volume:
                    raise CompileError(f"{op} instance {index} of {key} removed no material")
                target.Shape = cut
                self.voids[member] = (copy, owner)
            members.append(member)

        self.instances[name] = members
        return members

    def _profile_face(self, sketch: dict[str, Any], op: str) -> tuple[Any, Any]:
        """Build the planar face a sketch describes, and return it with its plane normal.

        Anchored the same way `extrude` anchors: a rect by its corner at the plane origin,
        a circle by its centre, so a profile means the same thing whichever op consumes it.
        """
        Vector = self.FreeCAD.Vector
        rotation = self._plane_frame(sketch.get("plane"))
        normal = rotation.multVec(Vector(0, 0, 1))

        if "circle" in sketch:
            circle = sketch["circle"]
            centre = self._resolve_anchor(circle.get("center"), normal)
            radius = self._positive(circle.get("r"), "circle r")
            wire = self.Part.Wire(self.Part.makeCircle(radius, centre, normal))
        elif "rect" in sketch:
            rect = sketch["rect"]
            corner = self._resolve_anchor(rect.get("center"), normal)
            width = self._positive(rect.get("w"), "rect w")
            height = self._positive(rect.get("h"), "rect h")
            local = [Vector(0, 0, 0), Vector(width, 0, 0), Vector(width, height, 0), Vector(0, height, 0)]
            points = [corner + rotation.multVec(point) for point in local]
            wire = self.Part.makePolygon([*points, points[0]])
        else:
            raise CompileError(f"{op} currently supports circle/rect profiles only")
        return self.Part.Face(wire), normal

    def _revolution_axis(self, value: Any, normal: Any, op: str) -> tuple[Any, Any]:
        """Resolve `axis=` to (point, direction), and insist it lies in the sketch plane.

        An axis along the plane normal sweeps the profile through itself: OCCT returns a
        "valid" solid of volume 0 rather than complaining, so the check has to be here.
        """
        Vector = self.FreeCAD.Vector
        if not isinstance(value, Ref) or not value.path:
            raise CompileError(f"{op} `axis` must name an axis, got {value!r}")

        if len(value.path) == 1 and value.path[0] in _PLANE_AXES:
            local_x, local_y = _PLANE_AXES[value.path[0]]
            base, direction = Vector(0, 0, 0), Vector(*local_x).cross(Vector(*local_y))
        elif len(value.path) == 2 and value.path[1] == "axis":
            if value.path[0] not in self.axes:
                raise CompileError(f"no axis recorded for {value.path[0]}")
            base, direction = self.axes[value.path[0]]
        else:
            raise CompileError(f"{op} `axis` must be a plane name or <feature>.axis, got {value!r}")

        if abs(direction.dot(normal)) > 1e-9:
            raise CompileError(
                f"{op} axis must lie in the sketch plane; this one is not perpendicular to the "
                "plane normal, so the profile would sweep through itself"
            )
        return base, direction

    def _revolution(self, sketch: dict[str, Any], args: dict[str, Any], op: str) -> Any:
        face, normal = self._profile_face(sketch, op)
        base, direction = self._revolution_axis(args.get("axis"), normal, op)
        angle = self._positive(args.get("angle"), f"{op} angle")
        if angle > 360:
            raise CompileError(f"{op} angle must be at most 360, got {angle:g}")
        try:
            solid = face.revolve(base, direction, angle)
        except Exception as exc:
            # OCCT reports this as StdFail_NotDone, which says nothing. A profile straddling
            # the axis sweeps through itself, and is by far the usual cause.
            raise CompileError(
                f"{op} could not be built; the profile probably crosses the axis instead of "
                "sitting to one side of it"
            ) from exc
        # A backstop rather than a reachable path: OCCT raises above for every degenerate
        # case reachable from DSL text today. Kept so a future kernel that returns garbage
        # instead of raising cannot slip an empty solid through.
        if not solid.isValid() or solid.Volume <= 0:
            raise CompileError(f"{op} produced no solid")
        return solid, direction

    def _revolve(self, name: str, args: dict[str, Any]) -> Any:
        """Sweep a profile about an axis (grammar.md §4.1)."""
        profile = args.get("profile")
        sketch = self.objects.get(str(profile)) if isinstance(profile, Ref) else None
        if not isinstance(sketch, dict):
            raise CompileError(f"revolve profile is not a compiled sketch: {profile}")
        solid, direction = self._revolution(sketch, args, "revolve")
        obj = self.doc.addObject("PartDesign::Feature", name)
        obj.Shape = solid
        self.objects[name] = obj
        # A revolve's ends face along its axis, so that is its build direction for §5 roles.
        self.axes[name] = (solid.CenterOfMass, direction)
        return obj

    def _groove(self, name: str, args: dict[str, Any]) -> Any:
        """A revolved cut into an existing body (grammar.md §4.1)."""
        owner, face = self._target_face(args.get("on"))
        profile = args.get("profile")
        sketch = self.objects.get(str(profile)) if isinstance(profile, Ref) else None
        if not isinstance(sketch, dict):
            raise CompileError(f"groove profile is not a compiled sketch: {profile}")
        tool, _ = self._revolution(sketch, args, "groove")

        # Seat the tool on the face it was told to cut. Without this the groove lands wherever
        # its own profile sketch happens to sit — for a corner-anchored rect, at the plane
        # origin — so `on=d.face_top` cut the *bottom* of the part while the volume removed
        # looked correct. Reading `on` and then discarding its position is the same defect as
        # parsing `plane` and ignoring it.
        # Measured along the face's OUTWARD normal, not the revolve axis: the tool has to be
        # seated against the face and extend inward, and which way "inward" points depends on
        # the face, not on which way the profile happened to sweep.
        normal = _face_normal(face)
        reach = max(vertex.Point.dot(normal) for vertex in tool.Vertexes)
        tool = tool.copy()
        tool.translate(normal * (face.CenterOfMass.dot(normal) - reach))

        target = self.objects[owner]
        cut = target.Shape.cut(tool)
        if cut.ShapeType == "Compound" and len(cut.Solids) == 1:
            cut = cut.Solids[0]
        if not cut.isValid():
            raise CompileError(f"groove produced an invalid solid on {owner}")
        if cut.Volume >= target.Shape.Volume:
            raise CompileError(f"groove removed no material from {owner}: it misses the solid")
        target.Shape = cut
        self.voids[name] = (tool, owner)
        return tool

    def _target_edges(self, value: Any, op: str):
        """Resolve an `on=<feature>.<edge_role>` argument to (owner name, edges)."""
        if not isinstance(value, Ref) or len(value.path) != 2:
            raise CompileError(f"{op} `on` must be a <feature>.<role> reference, got {value!r}")
        owner, role = value.path
        obj = self.objects.get(owner)
        if obj is None or not hasattr(obj, "Shape"):
            raise CompileError(f"{op} target is not a built solid: {owner}")
        if owner not in self.axes:
            raise CompileError(f"no build direction recorded for {owner}")
        _, direction = self.axes[owner]
        try:
            # Resolved from the body as it stands now, so an earlier op that reshaped it is
            # reflected here — that is what makes a reference survive its own edit chain.
            edges = resolve_edges(obj.Shape, direction, role)
        except RoleError as exc:
            raise CompileError(str(exc)) from exc
        return owner, edges

    def _round_edges(self, name: str, op: str, args: dict[str, Any]) -> Any:
        """fillet / chamfer: reshape a body along the edges a role names (grammar.md §4.1)."""
        owner, edges = self._target_edges(args.get("on"), op)
        key = "radius" if op == "fillet" else "dist"
        size = self._positive(args.get(key), f"{op} {key}")

        target = self.objects[owner]
        before = target.Shape.Volume
        try:
            build = target.Shape.makeFillet if op == "fillet" else target.Shape.makeChamfer
            result = build(size, edges)
        except Exception as exc:
            # OCCT reports an unbuildable blend as StdFail_NotDone, which says nothing about
            # why. The size relative to the feature is almost always the reason.
            raise CompileError(
                f"{op} of {size:g} on {owner} could not be built; it is probably too large "
                f"for the geometry it has to fit into"
            ) from exc
        if result.ShapeType == "Compound" and len(result.Solids) == 1:
            result = result.Solids[0]
        if not result.isValid():
            raise CompileError(f"{op} of {size:g} on {owner} produced an invalid solid")
        if result.Volume >= before:
            raise CompileError(f"{op} of {size:g} removed no material from {owner}")

        target.Shape = result
        self.modifiers[name] = owner
        return target

    def _pocket(self, name: str, args: dict[str, Any]) -> Any:
        """Cut into a face of an existing solid (grammar.md §4.1).

        The tool starts on the target face and travels *into* the material, so `depth` is
        measured from that face rather than from the origin — which is what makes the pocket
        follow its target when the target's parameters change.
        """
        owner, face = self._target_face(args.get("on"))
        depth = self._positive(args.get("depth"), "pocket depth")
        normal = _face_normal(face)
        into = normal * -1.0
        start = face.CenterOfMass

        if "circle" in args:
            circle = args["circle"]
            radius = self._positive(circle.get("r"), "circle r")
            centre = start
            if isinstance(circle.get("center"), Ref) and circle["center"].path != ["origin"]:
                axis_owner = circle["center"].path[0]
                if axis_owner not in self.axes:
                    raise CompileError(f"cannot centre a pocket on the axis of {axis_owner}")
                base, axis_dir = self.axes[axis_owner]
                # Slide the feature axis onto the target face.
                offset = (start - base).dot(normal) / axis_dir.dot(normal)
                centre = base + axis_dir * offset
            tool = self.Part.makeCylinder(radius, depth, centre, into)
        else:
            raise CompileError("pocket currently supports a circle profile only")

        target = self.objects[owner]
        cut = target.Shape.cut(tool)
        # OCCT hands a boolean result back wrapped in a Compound. One solid inside is still
        # one solid, and downstream code checks ShapeType, so unwrap rather than propagate
        # the packaging.
        if cut.ShapeType == "Compound" and len(cut.Solids) == 1:
            cut = cut.Solids[0]
        if not cut.isValid():
            raise CompileError(f"pocket produced an invalid solid on {owner}")
        if cut.Volume >= target.Shape.Volume:
            raise CompileError(f"pocket removed no material from {owner}: it misses the solid")
        target.Shape = cut
        self.voids[name] = (tool, owner)
        return tool

    def _record(self, target: str, op: str) -> dict[str, Any]:
        for record in self.history:
            if record["name"] == target:
                return record
        raise CompileError(f"{op} target does not exist: {target}")

    def _rebuild(self) -> None:
        """Replay the whole history onto a clean document.

        Replaying rather than patching is what makes a parameter change propagate: every
        downstream statement re-resolves its references against the rebuilt geometry, so a
        hole cut into `b.face_top` moves when `b` gets longer instead of being left behind.
        """
        history = self.history
        self._clear_geometry()
        for record in history:
            self._build(record)

    def edit(self, target: str, field_name: str, value: Any) -> None:
        """Change one argument and rebuild (grammar.md §4.1: op type unchanged, no re-binding)."""
        record = self._record(target, "edit")
        if field_name not in record["args"]:
            raise CompileError(
                f"{target} is a {record['op']} and has no {field_name} to edit; "
                f"it takes {', '.join(sorted(record['args']))}"
            )
        record["args"][field_name] = deepcopy(value)
        self._rebuild()

    def replace(self, target: str, op: str, args: dict[str, Any]) -> Any:
        """Swap the operation behind a name and rebuild (grammar.md §6)."""
        record = self._record(target, "replace")
        # The history is replayed in source order (grammar.md §3), so the replacement can
        # only name features that already exist at the target's position. The registry
        # accepts a later feature because it exists by the time the replace statement runs,
        # but replaying would reach the target before that feature had been built.
        position = self.history.index(record)
        earlier = {r["name"] for r in self.history[:position]}
        for ref in iter_refs(args):
            root = ref.path[0]
            if root in LITERAL_ROOTS or root in earlier:
                continue
            raise CompileError(
                f"replace cannot use {root}: it is declared after {target}, and the history "
                "is replayed in source order"
            )
        record["op"] = op
        record["args"] = deepcopy(args)
        self._rebuild()
        return self.objects.get(target)

    def finish(self) -> Any:
        """Return the whole model, fusing every solid the program built.

        Returning one body would silently hand downstream measurement a fragment
        of the described part, and which fragment would depend on declaration
        order rather than on modelling intent.
        """
        self.doc.recompute()
        solids = [obj.Shape for obj in self.objects.values() if hasattr(obj, "Shape")]
        if not solids:
            raise CompileError("program produced no solid")
        model = solids[0]
        for solid in solids[1:]:
            model = model.fuse(solid)
        if not model.isValid():
            raise CompileError("program produced an invalid solid")
        return model


def _translation(offset: Any):
    def place(shape: Any) -> Any:
        shape.translate(offset)
        return shape

    return place


def _rotation(base: Any, axis: Any, degrees: float):
    def place(shape: Any) -> Any:
        shape.rotate(base, axis, degrees)
        return shape

    return place


def _anonymous_name(index: int) -> str:
    """Key for an unnamed statement that no DSL identifier can collide with.

    `grammar.md` §2 defines `identifier ::= [a-zA-Z_][a-zA-Z0-9_]*`, so a name
    containing spaces or angle brackets is unreachable from source. The previous
    `__op_{index}` form was a legal identifier, and since the registry never sees
    auto-minted names its uniqueness guard could not protect the backend from a
    user feature of the same name.
    """
    return f"<anonymous {index}>"


def _whole_feature(value: Any, op: str) -> str:
    if not isinstance(value, Ref) or len(value.path) != 1 or value.index is not None:
        raise CompileError(f"{op} target must be a whole-feature reference")
    return value.path[0]


def compile_program(prog: Program, backend: Backend | None = None) -> Any:
    """Validate references and execute statements in source order."""
    # A backend we mint here is ours to release; one the caller passed in is not.
    owned = backend is None
    active_backend: Backend = backend if backend is not None else FreeCADBackend()
    # The registry is rebuilt per call, so the backend must start clean too — otherwise
    # a reused backend disagrees with it about which features exist.
    active_backend.reset()
    registry = ReferenceRegistry()
    try:
        for index, statement in enumerate(prog.statements):
            registry.register(statement)
            if statement.op == "edit":
                target = _whole_feature(statement.args.get("target"), "edit")
                field_ref = statement.args.get("set")
                if not isinstance(field_ref, Ref) or len(field_ref.path) != 1:
                    raise CompileError("edit set must be a bare field name")
                active_backend.edit(target, field_ref.path[0], statement.args.get("value"))
            elif statement.op == "replace":
                target = _whole_feature(statement.args.get("target"), "replace")
                replacement = statement.args["with"]
                if not isinstance(replacement, OpCall):
                    raise CompileError("replace `with` must be an operation call")
                active_backend.replace(target, replacement.op, replacement.args)
            else:
                name = statement.name if statement.name is not None else _anonymous_name(index)
                active_backend.feature(name, statement.op, statement.args)
        return active_backend.finish()
    except (CompileError, ReferenceError):
        raise
    except Exception as exc:
        raise CompileError(f"backend execution failed: {exc}") from exc
    finally:
        # Failed compiles leaked too, which is exactly the shape of a self-repair loop.
        if owned:
            active_backend.close()
