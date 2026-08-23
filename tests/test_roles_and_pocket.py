"""Role resolution and the first operation built on it (grammar.md §4.1, §5).

`face_top` is defined as a geometric query — "the planar face whose normal points along the
build direction and lies furthest along it" — not as an index. These tests exist to prove the
difference is real: the same reference must still select the right face after the feature's
parameters change.
"""

from __future__ import annotations

import math
from collections import Counter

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


# --- fillet and chamfer -----------------------------------------------------------


def _blend_faces(shape):
    return [f for f in shape.Faces if type(f.Surface).__name__ == "Cylinder"]


def test_fillet_rounds_the_edges_the_role_names():
    backend = built(PLATE + "\ne1 = fillet(on=b.edge_top, radius=3);")
    shape = backend.objects["b"].Shape
    assert shape.isValid()
    assert len(shape.Solids) == 1
    # Four blend faces, one per top edge, and the four corner patches OCCT adds.
    assert len(_blend_faces(shape)) == 4
    assert shape.Volume < 100 * 100 * 20
    # Each edge loses roughly (1 - pi/4) * r^2 of section; corners make it inexact.
    removed = 100 * 100 * 20 - shape.Volume
    assert removed == pytest.approx(4 * (1 - math.pi / 4) * 3**2 * 100, rel=0.05)


def test_chamfer_cuts_the_edges_the_role_names():
    backend = built(PLATE + "\ne1 = chamfer(on=b.edge_top, dist=3);")
    shape = backend.objects["b"].Shape
    assert shape.isValid()
    removed = 100 * 100 * 20 - shape.Volume
    # A 45-degree triangular prism per edge: d^2 / 2 in section.
    assert removed == pytest.approx(4 * (3**2 / 2) * 100, rel=0.05)


def test_a_fillet_removes_less_than_a_chamfer_of_the_same_size():
    """Geometric invariant: (1 - pi/4) r^2 is about 0.21 r^2, against d^2/2 at 0.5 d^2.

    Cheap to state and it would catch the two being wired to the same OCCT call.
    """
    rounded = built(PLATE + "\ne1 = fillet(on=b.edge_top, radius=3);").objects["b"].Shape
    cut = built(PLATE + "\ne1 = chamfer(on=b.edge_top, dist=3);").objects["b"].Shape
    assert rounded.Volume > cut.Volume


@pytest.mark.parametrize("length", [20, 60])
def test_an_edge_reference_survives_a_parameter_change(length):
    backend = built(
        f"plate = sketch(plane=XY, rect=[w=100, h=100]);\nb = extrude(profile=plate, length={length});\n"
        "e1 = fillet(on=b.edge_top, radius=3);"
    )
    blends = _blend_faces(backend.objects["b"].Shape)
    assert len(blends) == 4
    # The blend sits at the top of the plate wherever the top now is.
    assert max(f.CenterOfMass.z for f in blends) == pytest.approx(length - 3 + 3 * 2 / math.pi, abs=0.5)


def test_an_edge_reference_re_resolves_after_the_body_is_restructured():
    """The strongest form of the claim: the reference survives a *structural* change.

    Boring the top face gives it a fifth edge — the bore rim — so `b.edge_top` now names
    five edges rather than four, and a later fillet rounds the rim too. Nothing about the
    fillet statement changed; it re-resolved against the body as it now stands.
    """
    from dsl.roles import resolve_edges as resolve

    plain = built(PLATE)
    assert len(resolve(*_shape_and_direction(plain), "edge_top")) == 4

    bored = built(PLATE + "\nh1 = pocket(on=b.face_top, circle=[center=b.axis, r=8], depth=10);")
    edges = resolve(*_shape_and_direction(bored), "edge_top")
    assert len(edges) == 5
    assert sorted(round(e.Length, 2) for e in edges) == [
        pytest.approx(2 * math.pi * 8, abs=0.01),
        100.0,
        100.0,
        100.0,
        100.0,
    ]

    both = built(
        PLATE + "\nh1 = pocket(on=b.face_top, circle=[center=b.axis, r=8], depth=10);"
        "\ne1 = fillet(on=b.edge_top, radius=3);"
    )
    surfaces = Counter(type(f.Surface).__name__ for f in both.objects["b"].Shape.Faces)
    # Four straight blends plus the bore wall are cylindrical; rounding the circular rim
    # produces a torus, which is the proof the rim was in the set the reference named.
    assert surfaces["Cylinder"] == 5
    assert surfaces["Toroid"] == 1


def test_fillet_and_chamfer_do_not_add_a_body_to_the_model():
    """They reshape an existing solid; grammar.md §5 gives them no roles and no geometry."""
    source = PLATE + "\ne1 = fillet(on=b.edge_top, radius=3);"
    backend = FreeCADBackend()
    model = compile_program(parse(source), backend)
    assert set(backend.objects) == {"plate", "b"}
    assert backend.modifiers == {"e1": "b"}
    assert model.Volume == pytest.approx(backend.objects["b"].Shape.Volume)


def test_an_unnamed_chamfer_works_like_the_spec_example():
    """grammar.md §7 ends with a bare `chamfer(on=body.edge_top, dist=1.5);`."""
    backend = built(PLATE + "\nchamfer(on=b.edge_top, dist=1.5);")
    assert backend.objects["b"].Shape.Volume < 100 * 100 * 20
    assert list(backend.modifiers.values()) == ["b"]


def test_a_blend_too_large_for_the_geometry_says_so():
    """OCCT reports StdFail_NotDone, which says nothing about why."""
    with pytest.raises(CompileError, match="probably too large for the geometry"):
        built(PLATE + "\ne1 = fillet(on=b.edge_top, radius=80);")


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (PLATE + "\ne1 = fillet(on=b, radius=3);", "must be a <feature>.<role>"),
        (PLATE + "\ne1 = fillet(on=b.face_top, radius=3);", "not an edge role: face_top"),
        (PLATE + "\ne1 = fillet(on=b.edge_top, radius=0);", "fillet radius must be positive"),
        (PLATE + "\ne1 = chamfer(on=b.edge_top, dist=-1);", "chamfer dist must be positive"),
    ],
)
def test_malformed_blends_are_rejected(source, message):
    with pytest.raises(CompileError, match=message):
        built(source)


# --- pattern and mirror -----------------------------------------------------------

BOX = "sk = sketch(plane=XY, rect=[w=10, h=6]);\nb = extrude(profile=sk, length=4);"
BOX_VOLUME = 10 * 6 * 4


def test_a_linear_pattern_repeats_the_body_along_the_given_axis():
    model = compile_program(
        parse(BOX + "\np1 = pattern(feature=b, type=linear, count=4, spacing=20, dir=YZ);"),
        FreeCADBackend(),
    )
    assert model.Volume == pytest.approx(4 * BOX_VOLUME)
    assert len(model.Solids) == 4
    # Four boxes 10 wide, stepped 20 apart from the origin.
    assert (model.BoundBox.XMin, model.BoundBox.XMax) == pytest.approx((0.0, 70.0))


def test_mirroring_reflects_across_the_named_plane():
    model = compile_program(parse(BOX + "\nm1 = mirror(feature=b, plane=YZ);"), FreeCADBackend())
    assert model.Volume == pytest.approx(2 * BOX_VOLUME)
    assert (model.BoundBox.XMin, model.BoundBox.XMax) == pytest.approx((-10.0, 10.0))
    # The other axis is untouched.
    assert (model.BoundBox.YMin, model.BoundBox.YMax) == pytest.approx((0.0, 6.0))


def test_instance_zero_is_the_source_itself():
    """grammar.md §8: `pat1[*]` expands to `pat1[0]` .. `pat1[count-1]`."""
    backend = built(BOX + "\np1 = pattern(feature=b, type=linear, count=3, spacing=20, dir=YZ);")
    assert backend.instances["p1"][0] == "b"
    assert len(backend.instances["p1"]) == 3


def test_an_instance_can_be_named_as_a_whole_feature():
    """`p1[2]` is a legal reference; `p1[2].role` is not, per the registry's own guard."""
    model = compile_program(
        parse(
            BOX + "\np1 = pattern(feature=b, type=linear, count=3, spacing=20, dir=YZ);"
            "\nm1 = mirror(feature=p1[2], plane=XZ);"
        ),
        FreeCADBackend(),
    )
    assert model.Volume == pytest.approx(4 * BOX_VOLUME)


def test_a_circular_pattern_of_a_pocket_bores_more_holes():
    backend = built(
        "plate = sketch(plane=XY, rect=[w=100, h=100]);\nb = extrude(profile=plate, length=20);\n"
        "sk2 = sketch(plane=XY, circle=[center=origin, r=5]);\nmark = extrude(profile=sk2, length=1);\n"
        "h1 = pocket(on=b.face_top, circle=[center=mark.axis, r=5], depth=10);\n"
        "p1 = pattern(feature=h1, type=circular, count=4, angle=90, axis=b.axis);"
    )
    # One pocket plus three patterned copies, all recorded as voids on the same body.
    assert len(backend.instances["p1"]) == 4
    assert all(owner == "b" for _, owner in backend.voids.values())
    assert backend.objects["b"].Shape.isValid()


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (BOX + "\np1 = pattern(feature=b, type=linear, count=3, spacing=20);", "needs `dir`"),
        (BOX + "\np1 = pattern(feature=b, type=circular, count=4, angle=90);", "needs `axis`"),
        (BOX + "\np1 = pattern(feature=b, type=linear, count=1, spacing=5, dir=YZ);", "at least 2"),
    ],
)
def test_malformed_replications_are_rejected_by_the_backend(source, message):
    with pytest.raises(CompileError, match=message):
        built(source)


def test_an_unknown_pattern_type_is_caught_by_the_parser():
    """`type` is a closed set, and the parser already enforces it — the earliest possible layer."""
    from dsl.parser import ParseError

    with pytest.raises(ParseError, match="type must be one of"):
        built(BOX + "\np1 = pattern(feature=b, type=helical, count=3, spacing=5, dir=YZ);")


@pytest.mark.parametrize(
    "source",
    [
        BOX + "\nm1 = mirror(feature=b, plane=diagonal);",
        BOX + "\nm1 = mirror(feature=p9[0], plane=XZ);",
    ],
    ids=["unknown mirror plane", "unknown source feature"],
)
def test_unknown_references_are_caught_above_the_backend(source):
    """`diagonal` and `p9` are bare identifiers, so they read as feature references.

    Neither is in LITERAL_ROOTS, so the registry rejects them before any backend runs and
    keeps its own error class. The backend's guards for these are therefore unreachable from
    DSL text and stand only for programmatic callers.
    """
    from dsl.registry import ReferenceError

    with pytest.raises(ReferenceError):
        built(source)


def test_an_instance_index_past_the_end_is_rejected():
    with pytest.raises(CompileError, match=r"p1\[9\] is out of range; p1 has 3 instances"):
        built(
            BOX + "\np1 = pattern(feature=b, type=linear, count=3, spacing=20, dir=YZ);"
            "\nm1 = mirror(feature=p1[9], plane=XZ);"
        )


def test_a_replication_that_lands_on_the_original_is_rejected():
    """A cylinder on the axis, mirrored across a plane containing that axis, is itself.

    Silently producing a coincident copy would inflate every volume and IoU measurement
    while looking like a successful edit.
    """
    with pytest.raises(CompileError, match="produces an instance on top of the original"):
        built(
            "sk = sketch(plane=XY, circle=[center=origin, r=2]);\nb = extrude(profile=sk, length=9);\n"
            "m1 = mirror(feature=b, plane=YZ);"
        )


def test_the_spec_worked_example_is_geometrically_degenerate():
    """grammar.md §7 patterns a hole about the very axis the hole is centred on.

    Four copies at 90 degrees all land in the same place. The spec's own example does not
    describe a buildable model, which is worth knowing before it is used as a benchmark.
    """
    with pytest.raises(CompileError, match="produces an instance on top of the original"):
        built(
            "sk1 = sketch(plane=XY, circle=[center=origin, r=20]);\nbody = extrude(profile=sk1, length=200);\n"
            "h1 = pocket(on=body.face_top, circle=[center=body.axis, r=6], depth=180);\n"
            "p1 = pattern(feature=h1, type=circular, count=4, angle=90, axis=body.axis);"
        )


# --- the two rules that make a role a description rather than a guess ---------------


def test_face_top_is_the_furthest_candidate_when_several_face_the_same_way():
    """A bored body has two upward-facing planar faces: the top, and the pocket floor.

    Both satisfy "normal points along the build direction", so the rule has to be the
    *furthest* one. Picking the nearest would silently return the floor of the hole.
    """
    backend = built(PLATE + "\nh1 = pocket(on=b.face_top, circle=[center=b.axis, r=20], depth=8);")
    shape, direction = _shape_and_direction(backend)

    upward = [
        f
        for f in shape.Faces
        if type(f.Surface).__name__ == "Plane" and f.normalAt(0.5, 0.5).dot(direction) > 0.999
    ]
    assert len(upward) == 2, "expected the top face and the pocket floor"

    top = resolve_face(shape, direction, "face_top")
    assert top.CenterOfMass.z == pytest.approx(20.0)
    assert top.CenterOfMass.z == pytest.approx(max(f.CenterOfMass.z for f in upward))
    # The floor sits 8 mm down and must not be what the role returns.
    assert min(f.CenterOfMass.z for f in upward) == pytest.approx(12.0)


def test_two_faces_equally_far_along_the_direction_are_ambiguous():
    """Ambiguity raises rather than picking, or a role is a coin flip dressed as a name.

    Two separate bodies with coplanar tops give the fused model two equally-far upward
    faces; no single face answers "the top one".
    """
    import Part

    left = Part.makeBox(10, 10, 10)
    right = Part.makeBox(10, 10, 10, FreeCAD.Vector(30, 0, 0))
    pair = left.fuse(right)
    up = FreeCAD.Vector(0, 0, 1)

    with pytest.raises(RoleError, match="face_top is ambiguous: 2 coplanar faces"):
        resolve_face(pair, up, "face_top")


def test_a_face_only_counts_as_facing_the_direction_if_it_really_does():
    """A sloped face is not the top face, however far along it reaches.

    Tilting a box means no face is square to +Z any more, so `face_top` has no answer —
    which is the correct one. A tolerance loose enough to admit a 45-degree face would
    return one anyway.
    """
    import Part

    tilted = Part.makeBox(10, 10, 10)
    tilted.rotate(FreeCAD.Vector(0, 0, 0), FreeCAD.Vector(1, 0, 0), 45)
    up = FreeCAD.Vector(0, 0, 1)

    with pytest.raises(RoleError, match="face_top does not exist"):
        resolve_face(tilted, up, "face_top")

    # Square it back up and the same call succeeds, so the rejection was about alignment.
    tilted.rotate(FreeCAD.Vector(0, 0, 0), FreeCAD.Vector(1, 0, 0), -45)
    assert resolve_face(tilted, up, "face_top").Area == pytest.approx(100.0)


def test_a_patterned_pocket_that_steps_off_the_body_is_rejected():
    """The instance is not coincident, it simply misses — a distinct failure from the source's.

    Without this the copy cuts nothing and the pattern reports success while producing
    fewer holes than the program asked for.
    """
    with pytest.raises(CompileError, match="pattern instance 1 of h1 removed no material"):
        built(
            "plate = sketch(plane=XY, rect=[w=30, h=30]);\nb = extrude(profile=plate, length=10);\n"
            "h1 = pocket(on=b.face_top, circle=[center=b.axis, r=4], depth=5);\n"
            "p1 = pattern(feature=h1, type=linear, count=2, spacing=200, dir=YZ);"
        )


# --- revolve and groove -----------------------------------------------------------

DISC = "sk = sketch(plane=XZ, rect=[w=30, h=10]);\nd = revolve(profile=sk, axis=XY, angle=360);"


def test_a_full_revolve_sweeps_the_profile_all_the_way_round():
    """An XZ rect turned about Z is a disc of outer radius w and height h."""
    shape = built(DISC).objects["d"].Shape
    assert shape.isValid()
    assert shape.Volume == pytest.approx(math.pi * 30**2 * 10)
    # Two flat ends and one cylindrical wall.
    assert len(shape.Faces) == 3


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_a_partial_revolve_sweeps_exactly_that_fraction(angle):
    shape = built(DISC.replace("angle=360", f"angle={angle}")).objects["d"].Shape
    assert shape.Volume == pytest.approx(math.pi * 30**2 * 10 * angle / 360)


def test_the_revolve_axis_must_lie_in_the_sketch_plane():
    """OCCT does not complain here — it returns a "valid" solid of volume 0.

    Turning a profile about its own plane normal sweeps it through itself. Since the
    kernel accepts that silently, the check has to be ours.
    """
    with pytest.raises(CompileError, match="axis must lie in the sketch plane"):
        built("sk = sketch(plane=XZ, rect=[w=30, h=10]);\nd = revolve(profile=sk, axis=XZ, angle=360);")


def test_a_revolve_beyond_a_full_turn_is_rejected():
    with pytest.raises(CompileError, match="angle must be at most 360"):
        built(DISC.replace("angle=360", "angle=400"))


def test_a_revolve_exposes_the_roles_the_spec_gives_it():
    """grammar.md §5 lists face_top, face_bottom, wall and the edges for `revolve`.

    Its build direction is the revolve axis, which is what makes "top" mean anything.
    """
    backend = built(DISC)
    shape, direction = _shape_and_direction(backend, "d")

    top = resolve_face(shape, direction, "face_top")
    bottom = resolve_face(shape, direction, "face_bottom")
    assert top.Area == pytest.approx(math.pi * 30**2)
    assert top.CenterOfMass.z == pytest.approx(10.0)
    assert bottom.CenterOfMass.z == pytest.approx(0.0)
    assert len(resolve_face(shape, direction, "wall")) == 1
    assert len(resolve_edges(shape, direction, "edge_top")) == 1


def test_a_revolve_can_be_pocketed_and_filleted_like_any_other_body():
    shape = (
        built(
            "sk = sketch(plane=XZ, rect=[w=40, h=20]);\nd = revolve(profile=sk, axis=XY, angle=360);\n"
            "h = pocket(on=d.face_top, circle=[center=d.axis, r=8], depth=8);\n"
            "e = fillet(on=d.edge_top, radius=2);"
        )
        .objects["d"]
        .Shape
    )
    assert shape.isValid()
    assert shape.Volume < math.pi * 40**2 * 20


def test_groove_cuts_a_revolved_ring_out_of_a_body():
    disc = "sk = sketch(plane=XZ, rect=[w=40, h=20]);\nd = revolve(profile=sk, axis=XY, angle=360);\n"
    shape = (
        built(
            disc
            + "g = sketch(plane=XZ, rect=[w=30, h=5]);\ngr = groove(on=d.face_top, profile=g, axis=XY, angle=360);"
        )
        .objects["d"]
        .Shape
    )
    assert shape.isValid()
    assert shape.Volume == pytest.approx(math.pi * 40**2 * 20 - math.pi * 30**2 * 5)


def test_a_groove_is_recorded_as_a_void_so_finish_does_not_restore_it():
    disc = "sk = sketch(plane=XZ, rect=[w=40, h=20]);\nd = revolve(profile=sk, axis=XY, angle=360);\n"
    source = (
        disc
        + "g = sketch(plane=XZ, rect=[w=30, h=5]);\ngr = groove(on=d.face_top, profile=g, axis=XY, angle=360);"
    )
    backend = FreeCADBackend()
    model = compile_program(parse(source), backend)
    assert "gr" in backend.voids
    assert model.Volume == pytest.approx(math.pi * 40**2 * 20 - math.pi * 30**2 * 5)


def test_a_groove_that_misses_the_body_is_rejected():
    """`_groove` carries its own no-material guard, so it needs its own test.

    Placing the tool clear of the disc takes a throwaway body whose axis supplies the
    radius, because a profile can only be anchored on `origin` or `<feature>.axis`. The
    contortion is the point of #28.
    """
    with pytest.raises(CompileError, match="groove removed no material"):
        built(
            "sk = sketch(plane=XZ, rect=[w=40, h=20]);\nd = revolve(profile=sk, axis=XY, angle=360);\n"
            "mk = sketch(plane=XZ, rect=[w=200, h=10]);\nmark = extrude(profile=mk, length=1);\n"
            "g = sketch(plane=XZ, circle=[center=mark.axis, r=5]);\n"
            "gr = groove(on=d.face_top, profile=g, axis=XY, angle=360);"
        )


def test_a_groove_is_seated_on_the_face_it_was_told_to_cut():
    """`on=` has to place the cut, not merely name the body.

    The volume alone cannot catch this: a groove that lands at the plane origin removes
    exactly as much material as one seated on the top face. Only the position differs, and
    the first version of this operation cut the *bottom* of a part whose program said
    `on=d.face_top`. Found by rendering the solid and looking at it.
    """
    backend = built(
        "sk = sketch(plane=XZ, rect=[w=40, h=20]);\nd = revolve(profile=sk, axis=XY, angle=360);\n"
        "g = sketch(plane=XZ, rect=[w=30, h=6]);\n"
        "gr = groove(on=d.face_top, profile=g, axis=XY, angle=360);"
    )
    tool, owner = backend.voids["gr"]
    assert owner == "d"
    # The disc spans z 0..20, so a groove 6 deep from the top occupies 14..20.
    assert tool.BoundBox.ZMax == pytest.approx(20.0)
    assert tool.BoundBox.ZMin == pytest.approx(14.0)

    floor = [
        f
        for f in backend.objects["d"].Shape.Faces
        if type(f.Surface).__name__ == "Plane" and f.CenterOfMass.z == pytest.approx(14.0)
    ]
    assert len(floor) == 1, "the groove floor sits 6 mm below the top face"


def test_a_groove_on_the_bottom_face_cuts_upward_from_there():
    """The mirror case, so the fix cannot be a constant that happens to suit face_top."""
    backend = built(
        "sk = sketch(plane=XZ, rect=[w=40, h=20]);\nd = revolve(profile=sk, axis=XY, angle=360);\n"
        "g = sketch(plane=XZ, rect=[w=30, h=6]);\n"
        "gr = groove(on=d.face_bottom, profile=g, axis=XY, angle=360);"
    )
    tool, _ = backend.voids["gr"]
    assert tool.BoundBox.ZMin == pytest.approx(0.0)
    assert tool.BoundBox.ZMax == pytest.approx(6.0)
