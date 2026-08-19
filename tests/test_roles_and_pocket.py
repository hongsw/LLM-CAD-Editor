"""Role resolution and the first operation built on it (grammar.md §4.1, §5).

`face_top` is defined as a geometric query — "the planar face whose normal points along the
build direction and lies furthest along it" — not as an index. These tests exist to prove the
difference is real: the same reference must still select the right face after the feature's
parameters change.
"""

from __future__ import annotations

import math

import pytest

from dsl.compiler import CompileError, FreeCADBackend, compile_program
from dsl.parser import parse
from dsl.roles import RoleError, resolve, resolve_edges, resolve_face

pytest.importorskip("FreeCAD")

import FreeCAD  # noqa: E402


@pytest.fixture(autouse=True)
def close_freecad_documents():
    before = set(FreeCAD.listDocuments())
    yield
    for name in set(FreeCAD.listDocuments()) - before:
        FreeCAD.closeDocument(name)


def built(source: str):
    """Compile and hand back the backend, so tests can inspect individual features."""
    backend = FreeCADBackend()
    compile_program(parse(source), backend)
    return backend


PLATE = "plate = sketch(plane=XY, rect=[w=100, h=100]);\nb = extrude(profile=plate, length=20);"


def _shape_and_direction(backend, name="b"):
    return backend.objects[name].Shape, backend.axes[name][1]


# --- role resolution --------------------------------------------------------------


def test_face_top_and_bottom_are_the_ends_of_the_extrusion():
    backend = built(PLATE)
    shape, direction = _shape_and_direction(backend)

    top = resolve_face(shape, direction, "face_top")
    bottom = resolve_face(shape, direction, "face_bottom")

    assert top.Area == pytest.approx(100 * 100)
    assert bottom.Area == pytest.approx(100 * 100)
    assert top.CenterOfMass.z == pytest.approx(20.0)
    assert bottom.CenterOfMass.z == pytest.approx(0.0)


def test_wall_is_everything_that_is_not_an_end():
    backend = built(PLATE)
    shape, direction = _shape_and_direction(backend)
    walls = resolve_face(shape, direction, "wall")
    assert len(walls) == 4
    assert sum(face.Area for face in walls) == pytest.approx(4 * 100 * 20)


def test_a_cylinder_has_one_wall_face():
    backend = built(
        "sk = sketch(plane=XY, circle=[center=origin, r=10]);\nc = extrude(profile=sk, length=30);"
    )
    shape, direction = _shape_and_direction(backend, "c")
    walls = resolve_face(shape, direction, "wall")
    assert len(walls) == 1
    assert walls[0].Area == pytest.approx(2 * math.pi * 10 * 30)


def test_edge_roles_bound_the_corresponding_face():
    backend = built(PLATE)
    shape, direction = _shape_and_direction(backend)
    top_edges = resolve_edges(shape, direction, "edge_top")
    assert len(top_edges) == 4
    assert sum(edge.Length for edge in top_edges) == pytest.approx(4 * 100)
    assert all(edge.BoundBox.ZMax == pytest.approx(20.0) for edge in top_edges)


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
def test_roles_follow_the_build_direction_not_the_z_axis(plane):
    """`face_top` means "along the build direction", so a sketch on XZ or YZ resolves too."""
    backend = built(f"sk = sketch(plane={plane}, rect=[w=10, h=20]);\nb = extrude(profile=sk, length=30);")
    shape, direction = _shape_and_direction(backend)
    top = resolve_face(shape, direction, "face_top")
    assert top.Area == pytest.approx(10 * 20)
    # The top face sits a full extrusion length along the direction from the bottom one.
    bottom = resolve_face(shape, direction, "face_bottom")
    reach = (top.CenterOfMass - bottom.CenterOfMass).dot(direction)
    assert reach == pytest.approx(30.0)


@pytest.mark.parametrize("length", [10, 55, 200])
def test_face_top_tracks_a_parameter_change(length):
    """The point of a role: the same reference selects the right face at any size."""
    backend = built(
        f"plate = sketch(plane=XY, rect=[w=100, h=100]);\nb = extrude(profile=plate, length={length});"
    )
    shape, direction = _shape_and_direction(backend)
    assert resolve_face(shape, direction, "face_top").CenterOfMass.z == pytest.approx(length)


def test_an_unknown_role_names_the_ones_that_exist():
    backend = built(PLATE)
    shape, direction = _shape_and_direction(backend)
    with pytest.raises(RoleError, match="unknown role: sideways"):
        resolve(shape, direction, "sideways")


def test_floor_is_refused_by_name_rather_than_resolved_to_something_else():
    backend = built(PLATE)
    shape, direction = _shape_and_direction(backend)
    with pytest.raises(RoleError, match="only exposed by pocket/groove"):
        resolve(shape, direction, "floor")


# --- pocket -----------------------------------------------------------------------


def test_pocket_removes_exactly_the_material_it_should():
    backend = built(PLATE + "\nh1 = pocket(on=b.face_top, circle=[center=b.axis, r=8], depth=12);")
    shape = backend.objects["b"].Shape
    assert shape.isValid()
    assert len(shape.Solids) == 1
    assert shape.Volume == pytest.approx(100 * 100 * 20 - math.pi * 8**2 * 12)
    # The plate's outline is untouched; only material inside it is gone.
    box = shape.BoundBox
    assert (box.XMin, box.YMin, box.ZMin) == pytest.approx((0.0, 0.0, 0.0))
    assert (box.XMax, box.YMax, box.ZMax) == pytest.approx((100.0, 100.0, 20.0))


@pytest.mark.parametrize("length", [20, 45])
def test_a_pocket_follows_the_face_it_was_cut_into(length):
    """Depth is measured from the target face, so the hole moves with the face.

    Written against a coordinate the hole would stay put and, on a thicker plate, stop
    short of the surface entirely.
    """
    backend = built(
        f"plate = sketch(plane=XY, rect=[w=100, h=100]);\nb = extrude(profile=plate, length={length});\n"
        "h1 = pocket(on=b.face_top, circle=[center=b.axis, r=8], depth=12);"
    )
    shape = backend.objects["b"].Shape
    bores = [face for face in shape.Faces if type(face.Surface).__name__ == "Cylinder"]
    assert len(bores) == 1
    assert bores[0].BoundBox.ZMax == pytest.approx(length)
    assert bores[0].BoundBox.ZMin == pytest.approx(length - 12)


def test_a_pocket_is_not_fused_back_into_the_model():
    """finish() fuses `objects`; a pocket lives in `voids` or it would restore its own material."""
    source = PLATE + "\nh1 = pocket(on=b.face_top, circle=[center=b.axis, r=8], depth=12);"
    model = compile_program(parse(source), FreeCADBackend())
    assert model.Volume == pytest.approx(100 * 100 * 20 - math.pi * 8**2 * 12)


def test_pocket_into_the_bottom_face_cuts_upward():
    backend = built(PLATE + "\nh1 = pocket(on=b.face_bottom, circle=[center=b.axis, r=8], depth=12);")
    bores = [f for f in backend.objects["b"].Shape.Faces if type(f.Surface).__name__ == "Cylinder"]
    assert bores[0].BoundBox.ZMin == pytest.approx(0.0)
    assert bores[0].BoundBox.ZMax == pytest.approx(12.0)


def test_a_pocket_that_misses_the_solid_is_rejected():
    """Cutting with a tool that removes nothing is a silent no-op unless it is caught."""
    with pytest.raises(CompileError, match="removed no material"):
        built(
            # A rect is corner-anchored at the plane origin, so this plate's axis is at
            # (100, 100) — far outside the rod standing at the origin.
            "sk = sketch(plane=XY, circle=[center=origin, r=5]);\nrod = extrude(profile=sk, length=20);\n"
            "big = sketch(plane=XY, rect=[w=200, h=200]);\nplate = extrude(profile=big, length=2);\n"
            "h1 = pocket(on=rod.face_top, circle=[center=plate.axis, r=1], depth=5);"
        )


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (PLATE + "\nh1 = pocket(on=b, circle=[center=b.axis, r=8], depth=12);", "must be a <feature>.<role>"),
        (PLATE + "\nh1 = pocket(on=b.wall, circle=[center=b.axis, r=8], depth=12);", "names 4 faces"),
        (
            PLATE + "\nh1 = pocket(on=b.face_top, circle=[center=b.axis, r=8], depth=0);",
            "depth must be positive",
        ),
        (PLATE + "\nh1 = pocket(on=b.face_top, rect=[w=4, h=4], depth=12);", "circle profile only"),
    ],
)
def test_malformed_pockets_are_rejected(source, message):
    with pytest.raises(CompileError, match=message):
        built(source)


def test_pocket_still_reports_through_the_compile_error_contract():
    """Role failures surface as CompileError, so the per-layer metrics keep counting them."""
    with pytest.raises(CompileError) as excinfo:
        built(PLATE + "\nh1 = pocket(on=b.wall, circle=[center=b.axis, r=8], depth=12);")
    assert not isinstance(excinfo.value, RoleError)
