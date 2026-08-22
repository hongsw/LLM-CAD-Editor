"""
Truthful three-level instructions for a synthesized edit pair (docs/prompt-template.md §6).

`data/instruct/generate.py`'s docstring promises three levels — parameter / operation /
functional — and reaches them through a VLM. A VLM is not needed for a pair whose edit is
*known*: the numbers are recoverable from the two programs themselves, so the sentence can
be derived rather than guessed. That is what this module does. The VLM's job is the
remaining case, and that case is named (`InstructionUnavailable`), never stubbed out.

The facts are extracted by diffing the two parsed ASTs, not by widening the generator's
return value to carry what it chose. Three reasons, in order of weight:

1. It works for a *real* before/after pair, where no generator state exists at all.
2. The sentence is then derived from the very program the model must emit, so the text and
   the training target cannot disagree — the drift a remembered `params` dict invites.
3. It changes nothing in `data/synth/synthesize.py`, so `EditPair` and every existing
   consumer of `pairs.jsonl` keep working unchanged.

Everything here is kernel-free: it imports only `dsl.parser`, `dsl.ast` and `dsl.registry`,
so the whole instruction path is checkable on the CI path that has no FreeCAD.
"""

from __future__ import annotations

import re
from typing import Any

from dsl.ast import OpCall, Program, Quantity, Ref, Statement
from dsl.registry import ReferenceRegistry, iter_refs

INSTRUCTION_TEMPLATE_VERSION = "instruction-templates/v1"

#: Same three keys as `config/default.yaml`'s `operating.tiers`, so tier routing is a dict
#: lookup and not a mapping table that can drift.
LEVELS = ("parameter", "operation", "functional")

#: Role -> the phrase the functional level may use for it. An unmapped role is refused
#: rather than described vaguely.
_ROLE_PHRASE = {
    "edge_top": "top edge",
    "edge_bottom": "bottom edge",
    "face_top": "top face",
    "face_bottom": "bottom face",
    "wall": "side wall",
    "floor": "floor",
    "axis": "axis",
}

#: A numeral is a *whole* token, not a digit run inside a word or an English ordinal.
#: The lookbehind refuses a digit glued to an identifier (`sk2`) and refuses `.` so the
#: fractional half of `1.5` is never rescanned as a separate numeral `5`; the lookahead
#: refuses ordinals ("a 2nd flat" states no dimension). Both consumers were wrong without
#: it and in opposite directions: `pins_dimensions` would hand `verify/rules.py` an
#: `expected_volume` for a sentence that pinned nothing, and `check_no_fabricated_numbers`
#: would either bless "2nd" as the known fact 2 or reject it as fabricated depending on
#: which numbers the diff happened to find. A unit suffix is deliberately *not* excluded:
#: "999mm" must still be caught as a fabrication.
_NUMERAL_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!(?:st|nd|rd|th)\b)")
_QUOTED_RE = re.compile(r"`[^`]*`")


class InstructionUnavailable(Exception):
    """No rule recognises this edit, so a truthful instruction cannot be derived here.

    The sibling of `verify.visual.StageUnavailable` and `editor.model.ModelUnavailable`: a
    capability that is not present is reported as absent rather than filled with a guess. A
    vague instruction ("change the profile") is worse than no instruction — it would train
    the model to invent the numbers.
    """


class FabricatedNumber(Exception):
    """A rendered instruction states a number that is in no extracted fact.

    Raised at render time rather than discovered in a loss curve.
    """


# --- reading values out of the AST -------------------------------------------------


def _num(value: Any) -> int | float:
    if isinstance(value, Quantity):
        value = value.value
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise InstructionUnavailable(f"expected a number, got {value!r}")
    number = float(value)
    return int(number) if number.is_integer() else number


def _fmt(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:.3f}".rstrip("0").rstrip(".")


def _by_name(program: Program) -> dict[str, Statement]:
    return {st.name: st for st in program.statements if st.name is not None}


def _need(mapping: dict, key: str, what: str) -> Any:
    if key not in mapping:
        raise InstructionUnavailable(f"{what}: no {key!r}")
    return mapping[key]


def _ref_root(value: Any, what: str) -> str:
    if not isinstance(value, Ref) or not value.path:
        raise InstructionUnavailable(f"{what}: expected a reference, got {value!r}")
    return value.path[0]


def _square_sketch(statements: dict[str, Statement], sketch_name: str) -> int | float:
    """The side of a square rect sketch, refusing anything that is not square.

    The templates say "square"; a non-square rect would make that sentence false, and a
    sentence that is nearly true is the failure mode this whole module exists to avoid.
    """
    sketch = _need(statements, sketch_name, "profile sketch")
    rect = _need(sketch.args, "rect", f"sketch {sketch_name}")
    if not isinstance(rect, dict):
        raise InstructionUnavailable(f"sketch {sketch_name}: rect is not a key=value list")
    width, height = _num(_need(rect, "w", "rect")), _num(_need(rect, "h", "rect"))
    if width != height:
        raise InstructionUnavailable(f"sketch {sketch_name}: rect {width}x{height} is not square")
    return width


def _plate(statements: dict[str, Statement], body_name: str) -> tuple[int | float, int | float]:
    """(side, height) of a square extruded body, resolved through references.

    Resolved through `profile=`, never by position: `hole_pattern_change`'s program contains
    two rect sketches, so "the first rect" would pick the throwaway marker instead of the
    plate.
    """
    body = _need(statements, body_name, "body")
    if body.op != "extrude":
        raise InstructionUnavailable(f"{body_name} is a {body.op}, not an extrude")
    side = _square_sketch(statements, _ref_root(_need(body.args, "profile", body_name), body_name))
    return side, _num(_need(body.args, "length", body_name))


def _same_in_both(before: Any, after: Any, *, what: str) -> Any:
    """The value a template is about to call *unchanged*, proved unchanged.

    Every template here has at least one clause of the form "leaving the 40 mm by 40 mm by
    10 mm body unchanged". Reading that number out of the before-program alone makes the
    clause an assumption: if the edit also resized the body, the sentence states the old
    dimensions of a body that no longer has them, and the whole record is a confident lie
    that `check_no_fabricated_numbers` cannot see (the number *is* in the facts — it is just
    no longer true of the target). So the value is read from both programs and a
    disagreement is `InstructionUnavailable`: a compound edit no template covers is exactly
    the VLM's case.
    """
    if before != after:
        raise InstructionUnavailable(
            f"{what} changed from {before!r} to {after!r}, but every template for this edit "
            "kind calls it unchanged; a truthful sentence cannot be derived here"
        )
    return before


def _sketch_shape(statements: dict[str, Statement], sketch_name: str) -> str:
    sketch = statements.get(sketch_name)
    if sketch is None or sketch.op != "sketch":
        return ""
    for shape in ("circle", "rect", "polygon"):
        if shape in sketch.args:
            return shape
    return ""


# --- classification ----------------------------------------------------------------


def _replace_statement(program: Program) -> Statement | None:
    for statement in program.statements:
        if statement.op == "replace":
            return statement
    return None


def classify_edit(before: Program, after: Program) -> str | None:
    """Name the kind of edit, or `None` when no rule recognises it.

    `None` is the VLM's case and the only one `data/instruct/generate.py` covers.
    """
    before_named, after_named = _by_name(before), _by_name(after)

    replace = _replace_statement(after)
    if replace is not None:
        target = replace.args.get("target")
        replacement = replace.args.get("with")
        if isinstance(target, Ref) and isinstance(replacement, OpCall):
            old = before_named.get(target.path[0])
            if old is not None and old.op == "extrude" and replacement.op == "extrude":
                old_profile = old.args.get("profile")
                new_profile = replacement.args.get("profile")
                if isinstance(old_profile, Ref) and isinstance(new_profile, Ref):
                    was = _sketch_shape(before_named, old_profile.path[0])
                    now = _sketch_shape(after_named, new_profile.path[0])
                    if was == "circle" and now == "rect":
                        return "cylinder_to_prism"

    for name, old in before_named.items():
        new = after_named.get(name)
        if new is None:
            continue
        if old.op == "fillet" and new.op == "chamfer" and str(old.args.get("on")) == str(new.args.get("on")):
            return "fillet_to_chamfer"
        if old.op == "pattern" and new.op == "pattern":
            if str(old.args.get("feature")) != str(new.args.get("feature")):
                continue
            changed = str(old.args.get("count")) != str(new.args.get("count")) or str(
                old.args.get("angle")
            ) != str(new.args.get("angle"))
            if changed:
                return "hole_pattern_change"
    return None


# --- fact extraction ---------------------------------------------------------------


def _facts_cylinder_to_prism(before: Program, after: Program) -> dict[str, Any]:
    before_named, after_named = _by_name(before), _by_name(after)
    replace = _replace_statement(after)
    assert replace is not None  # classify_edit found it
    target = _ref_root(replace.args["target"], "replace target")
    old = before_named[target]
    circle = _need(before_named[_ref_root(old.args["profile"], "profile")].args, "circle", "old profile")
    replacement = replace.args["with"]
    side = _square_sketch(after_named, _ref_root(replacement.args["profile"], "new profile"))

    position = next(i for i, st in enumerate(before.statements) if st.name == target)
    downstream = any(
        any(ref.path[0] == target for ref in iter_refs(st.args)) for st in before.statements[position + 1 :]
    )
    length = _num(_need(old.args, "length", target))
    new_length = _num(_need(replacement.args, "length", "replacement"))
    # All three levels assert the extrusion length survived: "keep the extrusion length at
    # {length} mm", "over the same {new_length} mm length", "without changing how far it
    # extends". A pair that changed both the profile and the length is a compound edit no
    # template covers, so it is refused rather than described with two different numbers.
    _same_in_both(length, new_length, what=f"the extrusion length of `{target}`")
    return {
        "target": target,
        "radius": _num(_need(circle, "r", "old profile circle")),
        "length": length,
        "side": side,
        "new_length": new_length,
        "has_downstream_refs": downstream,
    }


def _facts_fillet_to_chamfer(before: Program, after: Program) -> dict[str, Any]:
    before_named, after_named = _by_name(before), _by_name(after)
    name = next(
        n
        for n, st in before_named.items()
        if st.op == "fillet"
        and n in after_named
        and after_named[n].op == "chamfer"
        and str(st.args.get("on")) == str(after_named[n].args.get("on"))
    )
    edge = before_named[name].args["on"]
    if not isinstance(edge, Ref) or len(edge.path) != 2:
        raise InstructionUnavailable(f"fillet {name}: `on` is not a <feature>.<role> reference")
    role = edge.path[1]
    if role not in _ROLE_PHRASE:
        raise InstructionUnavailable(f"no phrase is defined for the role {role!r}")
    body_name = edge.path[0]
    side, height = _plate(before_named, body_name)
    # The operation level says "leaving the {side} mm by {side} mm by {height} mm body
    # unchanged" and the functional level says "leave the body itself alone". Both are
    # claims about the *after* program, so they are read out of it.
    after_side, after_height = _plate(after_named, body_name)
    _same_in_both(side, after_side, what=f"the side of the body `{body_name}`")
    _same_in_both(height, after_height, what=f"the height of the body `{body_name}`")
    return {
        "feature": name,
        "edge_ref": str(edge),
        "edge_role": role,
        "op_before": "fillet",
        "op_after": "chamfer",
        "param_before_name": "radius",
        "param_before_value": _num(_need(before_named[name].args, "radius", f"fillet {name}")),
        "param_after_name": "dist",
        "param_after_value": _num(_need(after_named[name].args, "dist", f"chamfer {name}")),
        "side": side,
        "height": height,
    }


def _facts_hole_pattern_change(before: Program, after: Program) -> dict[str, Any]:
    before_named, after_named = _by_name(before), _by_name(after)
    name = next(
        n
        for n, st in before_named.items()
        if st.op == "pattern"
        and n in after_named
        and after_named[n].op == "pattern"
        and str(st.args.get("feature")) == str(after_named[n].args.get("feature"))
    )
    old, new = before_named[name], after_named[name]
    feature = _ref_root(_need(old.args, "feature", f"pattern {name}"), f"pattern {name}")
    pocket = _need(before_named, feature, "patterned feature")
    if pocket.op != "pocket":
        raise InstructionUnavailable(f"{feature} is a {pocket.op}, not a pocket")
    circle = _need(pocket.args, "circle", f"pocket {feature}")
    plate_name = _ref_root(_need(pocket.args, "on", f"pocket {feature}"), f"pocket {feature}")
    side, height = _plate(before_named, plate_name)
    hole_r = _num(_need(circle, "r", f"pocket {feature}"))
    depth = _num(_need(pocket.args, "depth", f"pocket {feature}"))

    # The operation level ends "the {hole_r} mm radius, {depth} mm deep hole and the {side}
    # mm by {side} mm by {height} mm plate stay as they are", and the functional level ends
    # "keeping them the same size and depth". Four claims about the after-program, so all
    # four are read out of it rather than assumed from the before-program.
    after_pocket = _need(after_named, feature, "patterned feature (after)")
    if after_pocket.op != "pocket":
        raise InstructionUnavailable(f"{feature} became a {after_pocket.op}, so the hole did not stay")
    after_circle = _need(after_pocket.args, "circle", f"pocket {feature} (after)")
    after_plate = _ref_root(
        _need(after_pocket.args, "on", f"pocket {feature} (after)"), f"pocket {feature} (after)"
    )
    _same_in_both(plate_name, after_plate, what=f"the body `{feature}` is cut into")
    after_side, after_height = _plate(after_named, after_plate)
    _same_in_both(side, after_side, what=f"the side of the plate `{plate_name}`")
    _same_in_both(height, after_height, what=f"the height of the plate `{plate_name}`")
    _same_in_both(
        hole_r, _num(_need(after_circle, "r", f"pocket {feature} (after)")), what=f"the radius of `{feature}`"
    )
    _same_in_both(
        depth,
        _num(_need(after_pocket.args, "depth", f"pocket {feature} (after)")),
        what=f"the depth of `{feature}`",
    )

    axis = _need(old.args, "axis", f"pattern {name}")
    return {
        "pattern": name,
        "feature": feature,
        "axis": str(axis),
        "pattern_type": str(_need(old.args, "type", f"pattern {name}")),
        "before_count": _num(_need(old.args, "count", f"pattern {name}")),
        "after_count": _num(_need(new.args, "count", f"pattern {name}")),
        "before_angle": _num(_need(old.args, "angle", f"pattern {name}")),
        "after_angle": _num(_need(new.args, "angle", f"pattern {name}")),
        "hole_r": hole_r,
        "depth": depth,
        "side": side,
        "height": height,
        "plate": plate_name,
    }


_EXTRACTORS = {
    "cylinder_to_prism": _facts_cylinder_to_prism,
    "fillet_to_chamfer": _facts_fillet_to_chamfer,
    "hole_pattern_change": _facts_hole_pattern_change,
}


def target_references(program: Program) -> list[str]:
    """Every reference the target resolves — the same list `valid_refs=` is built from.

    Stored rather than only checked, so a later grammar or registry change that alters
    resolution is detectable by diffing a dataset file instead of silently re-blessing it.
    """
    registry = ReferenceRegistry()
    for statement in program.statements:
        registry.register(statement)
    return registry.valid_refs()


def diff_programs(before: Program, after: Program, *, kind: str | None = None) -> dict[str, Any]:
    """The facts about what changed, read out of the two ASTs.

    `kind` is the label the pair claims to carry. When it disagrees with what the programs
    show, the pair is refused: one of the two is a lie and neither can be trusted.
    """
    found = classify_edit(before, after)
    if found is None:
        raise InstructionUnavailable(
            "no rule recognises this edit, so no truthful instruction can be templated here; "
            "this is the case data/instruct/generate.py's VLM covers"
        )
    if kind is not None and kind != found:
        raise InstructionUnavailable(f"the pair is labelled {kind!r} but the programs show a {found!r} edit")

    before_names = {st.name for st in before.statements if st.name}
    after_names = [st.name for st in after.statements if st.name]
    facts: dict[str, Any] = {
        "kind": found,
        "target_ops": [st.op for st in after.statements],
        "target_names": after_names,
        "new_names": sorted(set(after_names) - before_names),
        "target_refs": target_references(after),
    }
    facts.update(_EXTRACTORS[found](before, after))
    return facts


# --- the templates (instruction-templates/v1) --------------------------------------


def _cylinder_to_prism_text(f: dict[str, Any]) -> dict[str, str]:
    target, side = f["target"], _fmt(f["side"])
    rebind = (
        f" so that the statements referring to `{target}`'s derived faces still resolve"
        if f["has_downstream_refs"]
        else ""
    )
    return {
        "parameter": (
            f"Set `{target}`'s profile to a {side} mm by {side} mm rectangle instead of a circle "
            f"of radius {_fmt(f['radius'])} mm, and keep the extrusion length at {_fmt(f['length'])} mm."
        ),
        "operation": (
            f"Replace `{target}` with an extrude of a {side} mm square sketch over the same "
            f"{_fmt(f['new_length'])} mm length, keeping the name `{target}`{rebind}."
        ),
        "functional": (
            f"Give `{target}` a flat-sided square cross-section instead of a round one, "
            "without changing how far it extends."
        ),
    }


def _fillet_to_chamfer_text(f: dict[str, Any]) -> dict[str, str]:
    edge = f["edge_ref"]
    side, height = _fmt(f["side"]), _fmt(f["height"])
    return {
        "parameter": (
            f"Change the treatment on `{edge}` from a fillet of radius "
            f"{_fmt(f['param_before_value'])} mm to a chamfer of distance "
            f"{_fmt(f['param_after_value'])} mm."
        ),
        "operation": (
            f"Replace the `fillet` on `{edge}` with `chamfer(on={edge}, "
            f"dist={_fmt(f['param_after_value'])})`, leaving the {side} mm by {side} mm by "
            f"{height} mm body unchanged."
        ),
        "functional": (
            f"Break the {_ROLE_PHRASE[f['edge_role']]} with a flat cut rather than a rounded "
            "blend, and leave the body itself alone."
        ),
    }


def _hole_pattern_change_text(f: dict[str, Any]) -> dict[str, str]:
    feature, kind = f["feature"], f["pattern_type"]
    before_count, after_count = f["before_count"], f["after_count"]
    if after_count > before_count:
        functional = (
            "Put more evenly spaced holes around the plate's axis than there are now, "
            "keeping them the same size and depth."
        )
    elif after_count < before_count:
        functional = (
            "Put fewer evenly spaced holes around the plate's axis than there are now, "
            "keeping them the same size and depth."
        )
    else:
        functional = (
            "Re-space the existing holes evenly around the plate's axis, keeping them the "
            "same size and depth."
        )
    return {
        "parameter": (
            f"Change the {kind} pattern of `{feature}` from {_fmt(before_count)} instances "
            f"{_fmt(f['before_angle'])} deg apart to {_fmt(after_count)} instances "
            f"{_fmt(f['after_angle'])} deg apart."
        ),
        "operation": (
            f"Re-run the {kind} `pattern` of `{feature}` about `{f['axis']}` with "
            f"count={_fmt(after_count)} and angle={_fmt(f['after_angle'])} instead of "
            f"count={_fmt(before_count)} and angle={_fmt(f['before_angle'])}; the "
            f"{_fmt(f['hole_r'])} mm radius, {_fmt(f['depth'])} mm deep hole and the "
            f"{_fmt(f['side'])} mm by {_fmt(f['side'])} mm by {_fmt(f['height'])} mm plate "
            "stay as they are."
        ),
        "functional": functional,
    }


_TEMPLATES = {
    "cylinder_to_prism": _cylinder_to_prism_text,
    "fillet_to_chamfer": _fillet_to_chamfer_text,
    "hole_pattern_change": _hole_pattern_change_text,
}


def _fact_numerals(facts: dict[str, Any]) -> set[str]:
    return {
        _fmt(value)
        for value in facts.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def check_no_fabricated_numbers(text: str, facts: dict[str, Any]) -> None:
    """Every numeral a sentence states must be a number the diff actually found.

    Backtick-quoted spans are exempt and stripped first: they hold identifiers (`h1`, `sk2`,
    `chamfer(on=..., dist=3)`), which are names and rendered code, not dimensions. A number
    outside them that came from nowhere is a fabrication, refused at render time.
    """
    allowed = _fact_numerals(facts)
    stated = set(_NUMERAL_RE.findall(_QUOTED_RE.sub("", text)))
    invented = sorted(stated - allowed)
    if invented:
        raise FabricatedNumber(f"instruction states {invented} which is in no extracted fact: {text!r}")


def render_instruction(facts: dict[str, Any], level: str) -> str:
    """One sentence for one level. A pure function of `facts`: same facts, same bytes."""
    if level not in LEVELS:
        raise InstructionUnavailable(f"unknown level {level!r}; expected one of {list(LEVELS)}")
    kind = facts.get("kind")
    if kind not in _TEMPLATES:
        raise InstructionUnavailable(f"no template covers the edit kind {kind!r}")
    text = _TEMPLATES[kind](facts)[level]
    if not text.strip() or text != text.strip():
        raise InstructionUnavailable(f"the {kind}/{level} template rendered empty or padded text")
    check_no_fabricated_numbers(text, facts)
    return text


def render_instructions(facts: dict[str, Any]) -> dict[str, str]:
    """All three levels. A record must not be silently downgraded to the ones that worked."""
    rendered = {level: render_instruction(facts, level) for level in LEVELS}
    if len(set(rendered.values())) != len(LEVELS):
        raise InstructionUnavailable(f"the {facts.get('kind')!r} templates do not distinguish the levels")
    return rendered


def pins_dimensions(text: str, facts: dict[str, Any]) -> bool:
    """Whether a sentence actually states a number, computed rather than hard-coded.

    Decides whether `expected_volume` may be handed to `verify/rules.py` for that level:
    failing a model on a dimension its instruction never gave would make the functional tier
    structurally unpassable and inflate stage-2 failures against G4.
    """
    allowed = _fact_numerals(facts)
    return bool(set(_NUMERAL_RE.findall(_QUOTED_RE.sub("", text))) & allowed)
