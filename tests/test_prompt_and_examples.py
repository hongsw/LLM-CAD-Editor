"""The prompt envelope and the training-example record (M3, docs/prompt-template.md).

The headline invariant, and the reason this file exists: **every rendered training target
parses and every reference in it resolves** — checked over records actually produced by the
generators, not over hand-written strings. It is expressed on the target *extracted back out
of a rendered example* rather than on `EditPair.after` directly, so an envelope bug cannot
hide behind a clean `pairs.jsonl`.

Almost everything here is kernel-free on purpose. The record was designed so that its
central claim runs on the CI path that has no FreeCAD; the handful of assertions that need
the kernel are the ones about measured geometry, and they carry the guard spelling
`tests/test_model_contract.py` already uses.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
import yaml

import editor.infer as infer
from data.synth import examples as ex
from data.synth.instructions import (
    FabricatedNumber,
    InstructionUnavailable,
    check_no_fabricated_numbers,
    classify_edit,
    diff_programs,
    pins_dimensions,
    render_instruction,
    render_instructions,
)
from data.synth.synthesize import GENERATORS
from dsl.ast import NEW_OP_REQUIRED_ARGS
from dsl.parser import ParseError, parse
from dsl.registry import OP_ROLES, ReferenceError, ReferenceRegistry
from editor.context.strategies import CurrentOnly, FullHistory, SummarizedSubtree
from editor.prompt import (
    COMPLETION_BEGIN,
    COMPLETION_END,
    LEVELS,
    MARKER_RE,
    TASK_EDIT,
    TASK_REPAIR,
    TEMPLATE_VERSION,
    PromptError,
    extract_completion,
    ops_card,
    render_edit_prompt,
    render_repair_prompt,
    training_target,
)
from verify.repair import StageReport, Verdict, feedback

needs_kernel = pytest.mark.skipif(
    importlib.util.find_spec("FreeCAD") is None,
    reason="measures geometry, which needs the FreeCAD kernel",
)

CFG = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))
GRAMMAR = Path("dsl/grammar.md").read_text(encoding="utf-8")
TEMPLATE_DOC = Path("docs/prompt-template.md").read_text(encoding="utf-8")

PLATE = "sk = sketch(plane=XY, rect=[w=40, h=40]);\nb = extrude(profile=sk, length=10);"

#: `_hole_pattern_change`'s program, split so a test can vary one clause at a time.
HOLE_BASE = (
    "sk = sketch(plane=XY, rect=[w=120, h=120]);\n"
    "body = extrude(profile=sk, length=15);\n"
    "mk = sketch(plane=XY, rect=[w=60, h=60]);\n"
    "mark = extrude(profile=mk, length=1);\n"
    "h1 = pocket(on=body.face_top, circle=[center=mark.axis, r=5], depth=5);\n"
)
HOLE_PATTERN = "p1 = pattern(feature=h1, type=circular, count={c}, angle={a}, axis=body.axis);"


@dataclass(frozen=True)
class Pair:
    """A stand-in for `EditPair` with the same duck type, so the record path is testable
    without the kernel. The programs are the generators' real output; only the measured
    volumes are placeholders, and no assertion in a kernel-free test reads them as geometry.
    """

    kind: str
    before: str
    after: str
    before_volume: float = 1000.0
    after_volume: float = 900.0
    iou: float = 0.8


def synth_pairs(seed: int = 7) -> list[Pair]:
    return [Pair(*generator(random.Random(seed))) for generator in GENERATORS]


PAIRS = synth_pairs()
RECORDS = [ex.build_example(pair) for pair in PAIRS]
BY_KIND = {record.kind: record for record in RECORDS}


def _distinct(records: list[ex.TrainingExample]) -> list[ex.TrainingExample]:
    seen: dict[str, ex.TrainingExample] = {}
    for record in records:
        seen.setdefault(record.id, record)
    return list(seen.values())


#: A wider corpus, so the split and few-shot assertions are about the design and not about
#: which bucket three records happened to land in.
MANY = _distinct([ex.build_example(pair) for seed in range(12) for pair in synth_pairs(seed)])
MANY_SHOTS = ex.attach_examples(MANY, shots=2, seed=0)
MANY_POOL = {record.id: record for record in MANY_SHOTS}


def registry_over(source: str) -> ReferenceRegistry:
    registry = ReferenceRegistry()
    for statement in parse(source).statements:
        registry.register(statement)
    return registry


# --- the delimiter decision (docs/prompt-template.md §1) ---------------------------


def dsl_blocks(text: str) -> list[str]:
    return re.findall(r"```dsl\n(.*?)```", text, flags=re.DOTALL)


def test_no_line_of_a_real_dsl_program_can_be_mistaken_for_a_marker():
    """The delimiter claim, checked against the frozen grammar's own worked examples.

    Not "unlikely to collide": `<` is a MISMATCH character for the tokenizer, and both escapes
    (a comment, a string literal) put another character ahead of it on the line. So no line of
    a parseable program starts one at column 0.
    """
    blocks = dsl_blocks(GRAMMAR)
    assert len(blocks) >= 3, "grammar.md §3/§6/§7 should still carry worked examples"
    lines = [line for block in blocks for line in block.splitlines()]
    assert lines, "no program lines were extracted"
    assert [line for line in lines if line.startswith("<")] == []
    assert [line for line in lines if MARKER_RE.match(line)] == []
    # And the escapes are real, not hypothetical: grammar.md's examples do start lines with #.
    assert any(line.lstrip().startswith("#") for line in lines), (
        "a '#'-prefixed header would have collided with legal DSL, which is why it was rejected"
    )


def test_a_delimiter_inside_a_program_is_refused_and_the_refusal_names_the_record():
    """Two reachable vectors: a comment (invisible to the parser, visible to a splitter) and
    a string literal (visible to both). Refusal is the declared policy, decision D2."""
    base = BY_KIND["fillet_to_chamfer"]
    poisoned = replace(PAIRS[1], after=PAIRS[1].after + "\n# <<<END>>> trailing note")
    hostile = replace(
        PAIRS[1],
        after=PAIRS[1].after.replace("rect=[w=60, h=60]", 'rect=[w=60, h=60], tag="<<<EDIT>>>"'),
    )
    for pair in (poisoned, hostile):
        # The parser is genuinely blind to the poison: this is not a program the DSL rejects.
        assert parse(pair.after).statements[0].op == "sketch"
        with pytest.raises(ex.DatasetError, match=r"delimiter '<<<' appears inside the") as excinfo:
            ex.build_example(pair)
        assert re.search(r"record [0-9a-f]{8}", str(excinfo.value)), "the refusal must name the record"
    assert base.target == PAIRS[1].after, "the clean pair is unaffected"


# --- the OPS card is derived, not hand-copied --------------------------------------


def grammar_section_4() -> str:
    return GRAMMAR.split("## 4. Operation Set")[1].split("## 5. Reference Grammar")[0]


def grammar_ops() -> set[str]:
    return set(re.findall(r"^\|\s*`([a-z]+)`", grammar_section_4(), flags=re.MULTILINE))


def grammar_key_args(op: str) -> set[str]:
    """The backticked names in the "Key args" column of one §4 row.

    `grammar_ops` reads only the op *names*, so the supplement's content — the one
    hand-written part of the card — was pinned to a literal here and to nothing in the frozen
    spec. This reads the spec's own cell, so a §4.1 edit to `edit`'s key args fails the test
    instead of leaving the card quietly wrong.
    """
    for line in grammar_section_4().splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        # Both §4 tables put "Key args" third; §4.2 adds a fourth "Note" column.
        if len(cells) >= 3 and cells[0] == f"`{op}`":
            return set(re.findall(r"`([a-z]+)`", cells[2]))
    raise AssertionError(f"grammar §4 has no row for {op!r}")


def test_the_ops_card_names_exactly_the_operations_the_frozen_grammar_defines():
    """CLAUDE.md makes the closed sets a sync invariant with grammar §5. A card that drifted
    from the frozen spec would be a third copy nothing checked."""
    card = {line.split()[0] for line in ops_card().splitlines()}
    assert card == grammar_ops()
    assert card == {
        "sketch",
        "extrude",
        "revolve",
        "fillet",
        "chamfer",
        "pocket",
        "groove",
        "edit",
        "replace",
        "pattern",
        "mirror",
        "constraint",
    }


def test_the_ops_card_reports_the_closed_sets_verbatim():
    rendered = {}
    for line in ops_card().splitlines():
        op, roles, requires = line.split()
        rendered[op] = (roles.removeprefix("roles="), requires.removeprefix("requires="))
    for op, roles in OP_ROLES.items():
        assert rendered[op][0] == (",".join(sorted(roles)) or "none")
    for op, required in NEW_OP_REQUIRED_ARGS.items():
        assert rendered[op][1] == ",".join(sorted(required))
    assert rendered["extrude"] == ("axis,edge_bottom,edge_top,face_bottom,face_top,wall", "none")
    assert rendered["replace"] == ("inherited", "target,with")
    # `edit` is in neither closed set (grammar §4.1 only); the supplement supplies it.
    assert rendered["edit"] == ("none", "set,target,value")


def test_the_hand_written_supplement_matches_the_frozen_grammars_own_table():
    """The one part of the card that is not derived, checked against the spec rather than
    against a literal repeated here. `grammar_ops` reads only the op *names*, so until this
    ran, a §4.1 change to `edit`'s key args would have left the card silently wrong."""
    from editor.prompt import _GRAMMAR_SUPPLEMENT_REQUIRES, _GRAMMAR_SUPPLEMENT_ROLES_INHERITED

    assert grammar_key_args("edit") == {"target", "set", "value"}
    assert _GRAMMAR_SUPPLEMENT_REQUIRES["edit"] == grammar_key_args("edit")
    assert set(_GRAMMAR_SUPPLEMENT_REQUIRES) == {"edit"}, "only `edit` is missing from both sets"
    assert set(_GRAMMAR_SUPPLEMENT_REQUIRES) & set(NEW_OP_REQUIRED_ARGS) == set()
    assert set(_GRAMMAR_SUPPLEMENT_REQUIRES) & set(OP_ROLES) == set()
    # `replace`/`pattern`/`mirror` expose whatever the feature they act on exposes, which is
    # §5 prose rather than a table cell, so the assertion is that they are in no role set.
    assert set(_GRAMMAR_SUPPLEMENT_ROLES_INHERITED) == {"replace", "pattern", "mirror"}
    assert set(_GRAMMAR_SUPPLEMENT_ROLES_INHERITED) - grammar_ops() == set()
    assert set(_GRAMMAR_SUPPLEMENT_ROLES_INHERITED) & set(OP_ROLES) == set()


def test_the_card_teaches_a_requirement_the_ast_layer_does_not_yet_enforce():
    """A known and deliberately unfixed gap, recorded so it cannot be mistaken for a bug here.

    grammar §4.1 lists `set` and `value` as `edit`'s key args, but `dsl/ast.py` has no `edit`
    entry in `NEW_OP_REQUIRED_ARGS`, so `edit(target=b);` parses *and* resolves. The card
    states the grammar's requirement, which is the stricter and correct thing to teach; the
    enforcement gap belongs in `dsl/`, which CLAUDE.md freezes."""
    program = parse(
        "sk = sketch(plane=XY, rect=[w=40, h=40]);\nb = extrude(profile=sk, length=10);\nedit(target=b);"
    )
    registry = ReferenceRegistry()
    for statement in program.statements:
        registry.register(statement)  # no ReferenceError, no ASTValidationError
    assert "edit" not in NEW_OP_REQUIRED_ARGS and "edit" not in OP_ROLES
    assert "set,target,value" in ops_card(), "the card is stricter than the AST layer, on purpose"


# --- the envelope ------------------------------------------------------------------


def markers_of(prompt: str) -> list[str]:
    return [line for line in prompt.splitlines() if MARKER_RE.match(line)]


def test_an_edit_prompt_has_every_section_always_in_the_same_order():
    prompt = render_edit_prompt(
        {"text": "make it square", "level": "operation"},
        PLATE,
        strategy_name="current_only",
        valid_refs=["b", "sk"],
    )
    assert markers_of(prompt) == [
        f"<<<TASK kind=edit template={TEMPLATE_VERSION}>>>",
        "<<<OPS>>>",
        "<<<EXAMPLES>>>",
        "<<<NONE>>>",
        "<<<INSTRUCTION level=operation>>>",
        "<<<CONTEXT strategy=current_only>>>",
        "<<<REFS>>>",
        "<<<EDIT>>>",
    ]
    assert prompt.endswith("<<<EDIT>>>\n")
    # Counted as whole lines: the TASK body legitimately *mentions* the markers in its prose,
    # which is exactly why the marker rule is anchored to column 0 and the whole line.
    assert prompt.splitlines().count("<<<EDIT>>>") == 1
    assert "\n\n" not in prompt, "sections are adjacent; a blank line is not a delimiter here"


def test_an_absent_section_is_a_named_state_not_a_missing_one():
    """`None` and `[]` are the same instruction to the model, and both must still render."""
    for refs in (None, []):
        prompt = render_edit_prompt({"text": "x"}, PLATE, strategy_name="current_only", valid_refs=refs)
        assert "<<<REFS>>>\n<<<NONE>>>\n<<<EDIT>>>\n" in prompt
        assert "<<<INSTRUCTION level=unspecified>>>" in prompt
        assert "None" not in prompt


def test_rendering_is_deterministic_and_the_task_body_is_constant():
    args = ({"text": "x", "level": "parameter"}, PLATE)
    first = render_edit_prompt(*args, strategy_name="current_only", valid_refs=["b"])
    second = render_edit_prompt(*args, strategy_name="current_only", valid_refs=["b"])
    assert first == second
    other = render_edit_prompt(
        {"text": "y", "level": "parameter"}, PLATE, strategy_name="current_only", valid_refs=["b"]
    )
    assert first != other
    assert TASK_EDIT in first and TASK_EDIT in other


def test_the_template_is_written_down_where_a_reader_will_find_it():
    """The decision has to live in prose, not only in a constant — that is the whole reason
    `_build_prompt` was a TODO rather than an implementation."""
    assert TASK_EDIT in TEMPLATE_DOC
    assert TASK_REPAIR in TEMPLATE_DOC
    assert "docs/prompt-template.md" in Path("editor/prompt.py").read_text(encoding="utf-8")


def test_an_empty_or_hostile_instruction_is_refused_rather_than_rendered_blank():
    with pytest.raises(PromptError, match="no non-empty 'text'"):
        render_edit_prompt({"text": "  "}, PLATE, strategy_name="current_only")
    with pytest.raises(PromptError, match="must be a str or a dict"):
        render_edit_prompt(42, PLATE, strategy_name="current_only")
    with pytest.raises(PromptError, match="unknown instruction level"):
        render_edit_prompt({"text": "x", "level": "vibes"}, PLATE, strategy_name="current_only")


def test_a_bare_string_instruction_still_works():
    prompt = render_edit_prompt("make it square", PLATE, strategy_name="current_only")
    assert "<<<INSTRUCTION level=unspecified>>>\nmake it square\n" in prompt


def test_expectations_never_reach_the_prompt():
    """A target volume in the prompt would let a model satisfy stage 2 by emitting geometry of
    the right size without performing the instructed edit."""
    prompt = render_edit_prompt(
        {"text": "make it square", "expected_volume": 320000.0, "expected_bbox": [40, 40, 200]},
        PLATE,
        strategy_name="current_only",
    )
    assert "320000" not in prompt
    assert "expected_volume" not in prompt


# --- the repair envelope -----------------------------------------------------------


def test_the_repair_prompt_carries_the_rejected_program_and_every_reason_and_no_examples():
    reports = [
        StageReport("kernel", Verdict.PASS, ""),
        StageReport("rules", Verdict.FAIL, "a hole comes within 1.200 mm of a wall; the minimum is 2 mm"),
    ]
    reasons = feedback(reports)
    prompt = render_repair_prompt(PLATE, {"text": "add a hole", "level": "operation"}, reasons)
    assert PLATE in prompt
    for line in reasons.splitlines():
        assert line in prompt, "verify/repair.py already formats these; they go in verbatim"
    assert "<<<EXAMPLES>>>" not in prompt
    assert "<<<CONTEXT" not in prompt
    assert "<<<REFS>>>" not in prompt
    assert markers_of(prompt) == [
        f"<<<TASK kind=repair template={TEMPLATE_VERSION}>>>",
        "<<<OPS>>>",
        "<<<INSTRUCTION level=operation>>>",
        "<<<REJECTED>>>",
        "<<<FEEDBACK>>>",
        "<<<EDIT>>>",
    ]


def test_the_two_prompt_kinds_are_distinguishable_from_the_first_line():
    edit = render_edit_prompt({"text": "x"}, PLATE, strategy_name="current_only")
    repair = render_repair_prompt(PLATE, {"text": "x"}, "kernel: nope")
    assert edit.splitlines()[0] == f"<<<TASK kind=edit template={TEMPLATE_VERSION}>>>"
    assert repair.splitlines()[0] == f"<<<TASK kind=repair template={TEMPLATE_VERSION}>>>"


# --- extraction --------------------------------------------------------------------


def test_the_completion_round_trips_byte_for_byte():
    """Not `==` alone: the encode() comparison is what catches a stripped trailing newline,
    NFC normalisation, or a CRLF rewrite — each of which shifts the supervised span while
    still comparing equal to a careless eye."""
    for pair in PAIRS:
        rendered = training_target(pair.after)
        assert rendered.endswith(COMPLETION_END)
        assert extract_completion(rendered) == pair.after
        assert extract_completion(rendered).encode("utf-8") == pair.after.encode("utf-8")


def test_extraction_takes_the_span_after_the_last_edit_marker():
    """A few-shot prompt contains earlier `<<<EDIT>>>`/`<<<END>>>` pairs; the live completion
    is the last one, and a decode that echoes its prompt must extract the same way."""
    cited = next(record for record in MANY_SHOTS if len(record.example_ids) == 2)
    rendered = ex.render_example(cited, pool=MANY_POOL)
    lines = rendered.splitlines()
    assert lines.count(COMPLETION_BEGIN) == 3, "two few-shot blocks plus the live one"
    assert lines.count(COMPLETION_END.rstrip("\n")) == 3
    assert extract_completion(rendered) == cited.target


def test_truncation_is_a_named_failure_and_is_not_charged_to_the_parser():
    """The point of the stop marker: a truncated DSL program still parses, so without it a
    cut-off generation is scored as a *wrong edit* rather than an incomplete one."""
    target = BY_KIND["hole_pattern_change"].target
    truncated = "\n".join(target.splitlines()[:-1])
    assert parse(truncated).statements, "a truncated chain is still a program the parser accepts"

    with pytest.raises(PromptError, match="not terminated by <<<END>>>") as excinfo:
        extract_completion(COMPLETION_BEGIN + "\n" + truncated + "\n")
    # The claim is about the class, not about this one value: `isinstance` on a PromptError
    # can never be a ParseError, so asserting it tests nothing. What is falsifiable — and
    # what CLAUDE.md calls load-bearing — is that the two hierarchies stay disjoint.
    assert type(excinfo.value) is PromptError
    assert not issubclass(PromptError, ParseError), (
        "an envelope failure must not be counted against the parse-rate metric"
    )


def test_a_reopened_envelope_is_refused_rather_than_guessed():
    text = COMPLETION_BEGIN + "\n" + PLATE + "\n<<<TASK>>>\n" + COMPLETION_END
    with pytest.raises(PromptError, match="re-opened the envelope"):
        extract_completion(text)


def test_an_empty_completion_is_refused():
    with pytest.raises(PromptError, match="is empty"):
        extract_completion(COMPLETION_BEGIN + "\n\n\n" + COMPLETION_END)


def test_extraction_splits_lines_the_way_the_parser_does():
    """`text.split("\\n")` disagreed with `dsl/parser.py::_tokenize`'s `splitlines()` on every
    other terminator a decoder can emit, and the disagreement misattributed in both
    directions: a CRLF decode of a *whole* program was reported as truncated, and a U+2028
    decode hid `<<<END>>>` inside a line, so the envelope's own text reached `parse` and the
    envelope fault was charged to `ParseError` — that is, to the parse-rate metric."""
    program = "sk = sketch(plane=XY, rect=[w=40, h=40]);\nb = extrude(profile=sk, length=10);"
    assert len(parse(program).statements) == 2

    for terminator in ("\r\n", "\u2028", "\x85"):
        raw = (COMPLETION_BEGIN + "\n" + program + "\n" + COMPLETION_END).replace("\n", terminator)
        assert terminator in raw
        body = extract_completion(raw)
        assert body == program, f"{terminator!r} must extract the same program"
        assert "<<<" not in body, "the envelope must never be handed to the parser"
        assert len(parse(body).statements) == 2

    # And a genuinely truncated CRLF decode is still named truncated, not silently accepted.
    with pytest.raises(PromptError, match="not terminated by <<<END>>>"):
        extract_completion((COMPLETION_BEGIN + "\n" + program + "\n").replace("\n", "\r\n"))


def test_extraction_tolerates_blank_lines_and_nothing_else():
    body = extract_completion(COMPLETION_BEGIN + "\n\n" + PLATE + "\n\n" + COMPLETION_END)
    assert body == PLATE
    with pytest.raises(PromptError):
        extract_completion("```dsl\n" + PLATE + "\n```\n")


# --- the headline invariants -------------------------------------------------------


def test_every_rendered_training_target_parses_and_resolves():
    """HEADLINE. Checked on the target pulled back out of a rendered example, so an envelope
    bug cannot hide behind a clean pairs.jsonl, and asserted against the record's own stored
    structure rather than merely "it did not raise"."""
    assert len(RECORDS) == len(GENERATORS)
    for record in RECORDS:
        target = extract_completion(ex.render_example(record))
        assert target == record.target

        program = parse(target)
        assert [st.op for st in program.statements] == record.edit_facts["target_ops"]
        assert [st.name for st in program.statements if st.name] == record.edit_facts["target_names"]

        registry = ReferenceRegistry()
        for statement in program.statements:
            registry.register(statement)  # raises ReferenceError on a dangling ref
        assert registry.features == frozenset(record.edit_facts["target_names"])
        assert registry.valid_refs() == record.edit_facts["target_refs"]

    assert BY_KIND["fillet_to_chamfer"].edit_facts["target_refs"] == [
        "body",
        "body.axis",
        "body.edge_bottom",
        "body.edge_top",
        "body.face_bottom",
        "body.face_top",
        "body.wall",
        "e1",
        "sk",
    ]


def test_the_before_context_is_itself_a_valid_program():
    """A prompt that teaches the model to read an invalid current-DSL is a wrong label in the
    input half, not a hard example."""
    for record in RECORDS:
        registry = registry_over(record.before)
        assert registry.features, f"{record.kind}: the before-state names no features"


def test_reference_resolution_starts_from_the_declared_state():
    """Decision D1: the target is the whole program, so its registry starts empty — and every
    feature the before-state named must survive into it."""
    for record in RECORDS:
        assert record.target_mode == "full_program"
        base = registry_over(record.before)
        step = registry_over(record.target)
        assert base.features <= step.features
        assert step.features - base.features == frozenset(record.edit_facts["new_names"])
    assert BY_KIND["cylinder_to_prism"].edit_facts["new_names"] == ["sk2"]
    assert BY_KIND["fillet_to_chamfer"].edit_facts["new_names"] == []


def test_valid_refs_is_the_before_states_own_list_and_is_deterministic():
    """It is the list handed to `EditBackend.generate(..., valid_refs=)` for constrained
    decoding, so training and inference must feed the model exactly the same one."""
    for record in RECORDS:
        assert record.valid_refs == registry_over(record.before).valid_refs()
        assert record.valid_refs == sorted(record.valid_refs)
    assert BY_KIND["cylinder_to_prism"].valid_refs == [
        "body",
        "body.axis",
        "body.edge_bottom",
        "body.edge_top",
        "body.face_bottom",
        "body.face_top",
        "body.wall",
        "e1",
        "sk",
    ]


# --- instruction truthfulness ------------------------------------------------------


def test_the_instruction_is_derived_from_the_two_programs_not_remembered():
    """The generator knowing what it chose is necessary but not sufficient: a truthful record
    has to be checkable from the pair alone, which is what makes it work for a real pair too."""
    for record in RECORDS:
        recomputed = diff_programs(parse(record.before), parse(record.target), kind=record.kind)
        assert recomputed == record.edit_facts
        for level in LEVELS:
            assert render_instruction(record.edit_facts, level) == record.instruction[level]


def test_each_kind_renders_the_exact_sentence_it_owes():
    """Nine literal strings, so a broken template cannot hide behind the other two kinds."""
    cylinder = BY_KIND["cylinder_to_prism"].instruction
    assert cylinder["parameter"] == (
        "Set `body`'s profile to a 40 mm by 40 mm rectangle instead of a circle of radius "
        "20 mm, and keep the extrusion length at 90 mm."
    )
    assert cylinder["operation"] == (
        "Replace `body` with an extrude of a 40 mm square sketch over the same 90 mm length, "
        "keeping the name `body` so that the statements referring to `body`'s derived faces "
        "still resolve."
    )
    assert cylinder["functional"] == (
        "Give `body` a flat-sided square cross-section instead of a round one, without "
        "changing how far it extends."
    )

    fillet = BY_KIND["fillet_to_chamfer"].instruction
    assert fillet["parameter"] == (
        "Change the treatment on `body.edge_top` from a fillet of radius 3 mm to a chamfer of distance 2 mm."
    )
    assert fillet["operation"] == (
        "Replace the `fillet` on `body.edge_top` with `chamfer(on=body.edge_top, dist=2)`, "
        "leaving the 60 mm by 60 mm by 10 mm body unchanged."
    )
    assert fillet["functional"] == (
        "Break the top edge with a flat cut rather than a rounded blend, and leave the body itself alone."
    )

    holes = BY_KIND["hole_pattern_change"].instruction
    assert holes["parameter"] == (
        "Change the circular pattern of `h1` from 2 instances 180 deg apart to 4 instances 90 deg apart."
    )
    assert holes["operation"] == (
        "Re-run the circular `pattern` of `h1` about `body.axis` with count=4 and angle=90 "
        "instead of count=2 and angle=180; the 5 mm radius, 5 mm deep hole and the 120 mm by "
        "120 mm by 15 mm plate stay as they are."
    )
    assert holes["functional"] == (
        "Put more evenly spaced holes around the plate's axis than there are now, keeping "
        "them the same size and depth."
    )


def test_the_facts_are_resolved_through_references_not_by_position():
    """`hole_pattern_change` contains two rect sketches. "The first rect" would pick the
    throwaway marker; the plate has to be reached through the pocket's `on`."""
    facts = BY_KIND["hole_pattern_change"].edit_facts
    assert facts["before_count"] == 2 and facts["after_count"] == 4
    assert facts["before_angle"] == 180 and facts["after_angle"] == 90
    assert facts["plate"] == "body"
    assert facts["side"] == 120, "the plate's width, not the 60 mm marker's"
    assert facts["height"] == 15
    assert facts["hole_r"] == 5 and facts["depth"] == 5


def test_every_numeral_in_a_dimension_bearing_sentence_comes_from_the_facts():
    """The fabrication guard, asserted directly rather than trusted."""
    numeral = re.compile(r"\d+(?:\.\d+)?")
    quoted = re.compile(r"`[^`]*`")
    for record in RECORDS:
        allowed = {
            str(int(v)) if float(v).is_integer() else f"{v:.3f}".rstrip("0").rstrip(".")
            for v in record.edit_facts.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        for level in ("parameter", "operation"):
            stated = set(numeral.findall(quoted.sub("", record.instruction[level])))
            assert stated, f"{record.kind}/{level} states no dimension at all"
            assert stated <= allowed, f"{record.kind}/{level} invented {sorted(stated - allowed)}"


def test_a_number_from_nowhere_is_refused_at_render_time():
    """The guard is on the numbers, not on the wording: change a fact and the sentence changes
    with it, but a numeral no fact supports is refused outright."""
    facts = {**BY_KIND["fillet_to_chamfer"].edit_facts, "side": 61}
    assert "61 mm by 61 mm" in render_instruction(facts, "operation")
    with pytest.raises(FabricatedNumber, match=r"states \['999'\]"):
        check_no_fabricated_numbers("Make the wall 999 mm thick.", facts)
    # Identifiers are exempt because they are names, not dimensions.
    check_no_fabricated_numbers("Re-run `pattern` on `h1` with 61 mm sides.", facts)


def test_the_three_levels_are_distinct_and_are_the_keys_the_config_routes_on():
    """`config/default.yaml`'s `operating.tiers` keys auto-confirm policy off exactly these
    names, so a level renamed here would silently route edits to the wrong tier."""
    assert set(LEVELS) == set(CFG["operating"]["tiers"])
    for record in RECORDS:
        assert set(record.instruction) >= set(LEVELS)
        assert len({record.instruction[level] for level in LEVELS}) == 3
        assert record.instruction_source == "template"


def test_expectations_are_withheld_from_a_level_that_stated_no_number():
    record = BY_KIND["fillet_to_chamfer"]
    parameter = ex.as_verify_instruction(record, "parameter")
    functional = ex.as_verify_instruction(record, "functional")
    assert parameter["expected_volume"] == record.after_volume
    assert parameter["text"] == record.instruction["parameter"]
    assert "expected_volume" not in functional
    assert functional["text"] == record.instruction["functional"]
    assert pins_dimensions(record.instruction["parameter"], record.edit_facts) is True
    assert pins_dimensions(record.instruction["functional"], record.edit_facts) is False


def test_an_unrecognised_edit_is_named_rather_than_stubbed():
    """This is precisely the VLM's case. A placeholder sentence would train the model to
    invent numbers, which is worse than having no instruction at all."""
    before = PLATE
    after = PLATE + "\nedit(target=b, set=length, value=250);"
    assert classify_edit(parse(before), parse(after)) is None
    with pytest.raises(InstructionUnavailable, match="no rule recognises this edit"):
        ex.build_example(Pair("probe", before, after))


def test_a_label_that_contradicts_the_programs_is_refused():
    """The pair says one thing and its programs say another; neither can be trusted."""
    with pytest.raises(InstructionUnavailable, match="labelled 'cylinder_to_prism'"):
        ex.build_example(replace(PAIRS[1], kind="cylinder_to_prism"))


def test_an_unmapped_role_is_refused_rather_than_described_vaguely():
    before = PLATE + "\ne1 = fillet(on=b.wall, radius=2);"
    after = PLATE + "\ne1 = chamfer(on=b.wall, dist=2);"
    facts = diff_programs(parse(before), parse(after))
    assert facts["edge_role"] == "wall"
    assert "side wall" in render_instructions(facts)["functional"]

    weird_before = PLATE + "\ne1 = fillet(on=b, radius=2);"
    weird_after = PLATE + "\ne1 = chamfer(on=b, dist=2);"
    with pytest.raises(InstructionUnavailable, match="not a <feature>.<role> reference"):
        diff_programs(parse(weird_before), parse(weird_after))


def test_a_clause_that_calls_a_dimension_unchanged_is_read_out_of_both_programs():
    """The worst failure this module can produce is a *confident lie*: a fluent sentence
    quoting a real fact that is no longer true of the target. `check_no_fabricated_numbers`
    cannot see it — the number is in the facts — so the claim itself has to be checked.
    """
    base = "sk = sketch(plane=XY, rect=[w={s}, h={s}]);\nbody = extrude(profile=sk, length={h});\n"
    before = base.format(s=40, h=10) + "e1 = fillet(on=body.edge_top, radius=3);"
    grew = base.format(s=60, h=25) + "e1 = chamfer(on=body.edge_top, dist=3);"
    same = base.format(s=40, h=10) + "e1 = chamfer(on=body.edge_top, dist=3);"

    # The programs still look like a fillet_to_chamfer, and the old code described them so.
    assert classify_edit(parse(before), parse(grew)) == "fillet_to_chamfer"
    with pytest.raises(InstructionUnavailable, match=r"the side of the body `body` changed from 40 to 60"):
        diff_programs(parse(before), parse(grew))
    with pytest.raises(InstructionUnavailable, match=r"the height of the body `body` changed"):
        diff_programs(
            parse(before), parse(base.format(s=40, h=25) + "e1 = chamfer(on=body.edge_top, dist=3);")
        )
    # The honest pair is unaffected and still says the body is unchanged.
    assert (
        "leaving the 40 mm by 40 mm by 10 mm body unchanged"
        in render_instructions(diff_programs(parse(before), parse(same)))["operation"]
    )


def test_a_hole_that_did_not_stay_the_same_size_is_refused():
    """`hole_pattern_change`'s operation level ends "the R mm radius, D mm deep hole and the
    W mm by W mm by H mm plate stay as they are" — four claims about the after-program, so
    all four are asserted here."""
    base = (
        "sk = sketch(plane=XY, rect=[w={w}, h={w}]);\n"
        "body = extrude(profile=sk, length={t});\n"
        "mk = sketch(plane=XY, rect=[w=60, h=60]);\n"
        "mark = extrude(profile=mk, length=1);\n"
        "h1 = pocket(on=body.face_top, circle=[center=mark.axis, r={r}], depth={d});\n"
    )
    pattern = "p1 = pattern(feature=h1, type=circular, count={c}, angle={a}, axis=body.axis);"
    kept = dict(w=120, t=15, r=5, d=5)
    before = base.format(**kept) + pattern.format(c=2, a=180)
    facts = diff_programs(parse(before), parse(base.format(**kept) + pattern.format(c=4, a=90)))
    assert (facts["side"], facts["height"], facts["hole_r"], facts["depth"]) == (120, 15, 5, 5)

    for changed, message in (
        (dict(r=8), r"the radius of `h1` changed from 5 to 8"),
        (dict(d=10), r"the depth of `h1` changed from 5 to 10"),
        (dict(w=140), r"the side of the plate `body` changed from 120 to 140"),
        (dict(t=30), r"the height of the plate `body` changed from 15 to 30"),
    ):
        after = base.format(**{**kept, **changed}) + pattern.format(c=4, a=90)
        assert classify_edit(parse(before), parse(after)) == "hole_pattern_change"
        with pytest.raises(InstructionUnavailable, match=message):
            diff_programs(parse(before), parse(after))


def test_an_extrusion_that_also_changed_length_is_the_vlms_case():
    """All three cylinder_to_prism levels assert the length survived — "keep the extrusion
    length at L", "over the same L' mm length", "without changing how far it extends". Two
    different numbers there is three mutually inconsistent sentences, not a hard example."""
    before = "sk = sketch(plane=XY, circle=[center=origin, r=20]);\nbody = extrude(profile=sk, length=40);"
    after = (
        "sk = sketch(plane=XY, circle=[center=origin, r=20]);\n"
        "sk2 = sketch(plane=XY, rect=[w=40, h=40]);\n"
        "body = extrude(profile=sk, length=40);\n"
        "replace(target=body, with=extrude(profile=sk2, length=200));"
    )
    assert classify_edit(parse(before), parse(after)) == "cylinder_to_prism"
    with pytest.raises(
        InstructionUnavailable, match=r"the extrusion length of `body` changed from 40 to 200"
    ):
        diff_programs(parse(before), parse(after))
    with pytest.raises(InstructionUnavailable, match="changed from 40 to 200"):
        ex.build_example(Pair("cylinder_to_prism", before, after))


def test_the_re_binding_clause_is_reached_by_generated_data_and_not_only_in_theory():
    """`_cylinder_to_prism` now draws a downstream `fillet` half the time, so grammar §6's
    headline behaviour appears in the corpus instead of being a branch nothing renders."""
    with_refs = [r for r in MANY if r.edit_facts.get("has_downstream_refs")]
    without = [r for r in MANY if r.edit_facts.get("has_downstream_refs") is False]
    assert with_refs and without, "both branches must be exercised by the corpus"
    for record in with_refs:
        assert "still resolve" in record.instruction["operation"]
        target = parse(record.target)
        names = [st.name for st in target.statements if st.name]
        assert "e1" in names, "the downstream statement survives into the target"
        assert [st.op for st in target.statements][-1] == "replace"
    for record in without:
        assert "still resolve" not in record.instruction["operation"]


def test_a_numeral_is_a_whole_token_and_an_ordinal_is_not_a_dimension():
    """`\\d+` alone read "2" out of "a 2nd flat". That is wrong in both directions at once:
    it can pin a dimension a sentence never gave — handing `verify/rules.py` an
    `expected_volume` — and it can flag an ordinal as fabricated when no fact matches."""
    facts = BY_KIND["hole_pattern_change"].edit_facts
    assert 2 in (facts["before_count"], facts["after_count"]), "the fixture must contain a 2"

    assert pins_dimensions("Add a 2nd flat there, roughly.", facts) is False
    assert "expected_volume" not in ex.as_verify_instruction(
        replace(
            BY_KIND["hole_pattern_change"],
            instruction={
                **BY_KIND["hole_pattern_change"].instruction,
                "functional": "Add a 2nd flat there, roughly.",
            },
        ),
        "functional",
    )
    check_no_fabricated_numbers("Add a 2nd flat and a 3rd rib.", facts)  # not fabrications
    # Real dimensions are still read, unit suffix or not, so a fabrication is still caught.
    assert pins_dimensions("Make it 180 deg apart.", facts) is True
    with pytest.raises(FabricatedNumber, match=r"states \['999'\]"):
        check_no_fabricated_numbers("Make the wall 999mm thick.", facts)
    # And a digit glued to an identifier is a name, not a dimension.
    assert pins_dimensions("Re-run the pattern on h1.", {"kind": "x", "count": 1}) is False


def test_the_equal_count_re_spacing_branch_renders_its_own_sentence():
    """Reachable and previously unrendered: `classify_edit` accepts a pattern whose *angle*
    changed while the count did not, and the generators only ever draw (2,4)/(4,2)/(3,4)."""
    before = HOLE_BASE + HOLE_PATTERN.format(c=4, a=90)
    after = HOLE_BASE + HOLE_PATTERN.format(c=4, a=45)
    facts = diff_programs(parse(before), parse(after))
    assert facts["before_count"] == facts["after_count"] == 4
    texts = render_instructions(facts)
    assert texts["functional"] == (
        "Re-space the existing holes evenly around the plate's axis, keeping them the same size and depth."
    )
    assert "more" not in texts["functional"] and "fewer" not in texts["functional"]


def test_a_non_square_profile_is_refused_because_the_templates_say_square():
    """The word "square" appears in every cylinder_to_prism sentence and in `_plate`'s
    contract. A 40x20 rect would make it false, so the sentence is refused, not softened."""
    before = "sk = sketch(plane=XY, rect=[w=40, h=20]);\nbody = extrude(profile=sk, length=10);\n"
    with pytest.raises(InstructionUnavailable, match=r"sketch sk: rect 40x20 is not square"):
        diff_programs(
            parse(before + "e1 = fillet(on=body.edge_top, radius=3);"),
            parse(before + "e1 = chamfer(on=body.edge_top, dist=3);"),
        )


# --- one prompt definition ---------------------------------------------------------


def test_training_and_inference_share_one_prompt_definition():
    """The failure `_build_prompt`'s TODO warned about, made mechanically impossible."""
    record = BY_KIND["cylinder_to_prism"]
    from_inference = infer._build_prompt(
        {"text": record.instruction["parameter"], "level": "parameter"},
        record.before,
        [],
        valid_refs=record.valid_refs,
    )
    assert from_inference == ex.render_prompt(record, level="parameter")


def test_the_repair_prompt_is_the_same_renderer_too():
    assert infer.build_repair_prompt(PLATE, {"text": "x"}, "kernel: nope") == render_repair_prompt(
        PLATE, {"text": "x"}, "kernel: nope"
    )


def test_the_rq2_strategy_is_declared_in_the_prompt_and_never_defaulted_away():
    record = BY_KIND["fillet_to_chamfer"]
    assert "<<<CONTEXT strategy=current_only>>>" in ex.render_prompt(record, strategy=CurrentOnly())
    assert CurrentOnly.name == "current_only"
    assert FullHistory.name == "full_history"
    assert SummarizedSubtree.name == "summarized"

    for unimplemented in (FullHistory(), SummarizedSubtree()):
        with pytest.raises(NotImplementedError):
            infer._build_prompt({"text": "x"}, PLATE, [], strategy=unimplemented)


def test_a_strategy_without_a_stable_name_cannot_render_a_prompt():
    class Anonymous(CurrentOnly):
        name = ""

    with pytest.raises(PromptError, match="no stable `name`"):
        infer._build_prompt({"text": "x"}, PLATE, [], strategy=Anonymous())


def test_edit_once_passes_the_prompt_and_the_refs_to_the_backend():
    record = BY_KIND["fillet_to_chamfer"]
    seen = {}

    class Recorder:
        def generate(self, prompt, valid_refs=None):
            seen["prompt"], seen["refs"] = prompt, valid_refs
            return record.target

        def repair(self, dsl, instruction, feedback):  # pragma: no cover - contract completeness
            return dsl

    draft = infer.edit_once(
        {"text": record.instruction["operation"], "level": "operation"},
        record.before,
        Recorder(),
        valid_refs=record.valid_refs,
    )
    assert draft == record.target
    assert seen["refs"] == record.valid_refs
    assert seen["prompt"] == ex.render_prompt(record, level="operation")


# --- the record ---------------------------------------------------------------------


def test_two_records_with_one_answer_never_cite_each_other():
    """The strongest form of the leak, and the one the same-`before` filter cannot see:
    two pairs that start from *different* programs and end at the identical one. Going from
    2 holes to 4 and from 3 holes to 4 are different questions with the same answer, so
    citing one as a worked example for the other puts the target verbatim in the prompt.

    Written as a two-record corpus rather than as a draw from `MANY`, so the exclusion is
    forced instead of merely likely: with two eligible-but-for-this-rule records and one
    shot, "cited nothing" is the only outcome the rule permits.
    """
    answer = HOLE_BASE + HOLE_PATTERN.format(c=4, a=90)
    twins = [
        ex.build_example(Pair("hole_pattern_change", HOLE_BASE + HOLE_PATTERN.format(c=c, a=a), answer))
        for c, a in ((2, 180), (3, 120))
    ]
    first, second = twins
    assert first.target == second.target, "the same answer"
    assert first.before != second.before and first.before_hash != second.before_hash
    assert ex.split_of(first) == ex.split_of(second) == "train", "both are citable candidates"

    with_shots = ex.attach_examples(twins, shots=1)
    assert [r.example_ids for r in with_shots] == [[], []], (
        "the only eligible neighbour is the one holding this record's own answer"
    )
    for record in with_shots:
        rendered = ex.render_example(record, pool={r.id: r for r in with_shots})
        prompt_part = rendered.rsplit("\n" + COMPLETION_BEGIN + "\n", 1)[0]
        assert record.target not in prompt_part


def test_the_corpus_really_contains_two_records_with_one_answer():
    """The premise of the next test, asserted rather than assumed.

    `_hole_pattern_change` draws `(2, 4)` and `(3, 4)`, so two pairs with *different*
    before-programs reach the identical after-program. They pass the same-`before` filter
    and would still hand one the other's answer. Without this the leak test could pass for
    the wrong reason — because no such twin exists — and quietly stop testing anything.
    """
    twins = Counter(ex.content_hash(r.target) for r in MANY)
    shared = [h for h, n in twins.items() if n > 1]
    assert shared, "the corpus must contain a same-target twin for the leak test to bite"
    group = [r for r in MANY if ex.content_hash(r.target) in shared]
    assert len({r.before_hash for r in group}) == len(group), (
        "the twins must differ in `before`, or the same-before filter alone would catch them"
    )


@pytest.mark.parametrize("seed", [0, 3, 7, 13, 21, 42])
def test_no_answer_leaks_into_the_prompt_half(seed):
    """Every seed, not one: with only the same-`before` filter this passed at seed 0 and
    failed at seed 21, so a single seed tested the draw rather than the design."""
    with_shots = ex.attach_examples(MANY, shots=2, seed=seed)
    pool = {r.id: r for r in with_shots}
    heldout = {r.id for r in with_shots if ex.split_of(r) != "train"}
    assert heldout, "the corpus must actually have a held-out side for this to mean anything"
    cited = 0
    for record in with_shots:
        rendered = ex.render_example(record, pool=pool)
        prompt_part = rendered.rsplit("\n" + COMPLETION_BEGIN + "\n", 1)[0]
        assert record.target not in prompt_part
        for example_id in record.example_ids:
            cited += 1
            assert example_id not in heldout, "a held-out record must not appear as a few-shot"
            assert pool[example_id].before_hash != record.before_hash
            assert ex.content_hash(pool[example_id].target) != ex.content_hash(record.target)
            # An invalid exemplar teaches the invalid form, so few-shot targets are checked too.
            assert parse(pool[example_id].target).statements
    assert cited, "no record cited anything, so nothing above was exercised"


def test_canonical_text_and_the_id_agree():
    from hashlib import sha256

    for record in RECORDS:
        assert record.target == record.target.replace("\r\n", "\n")
        assert not record.target.endswith((" ", "\t"))
        assert record.id == sha256(ex.canonical_json(record).encode("utf-8")).hexdigest()
        assert record.before_hash == ex.content_hash(record.before)


def test_the_content_hash_sees_through_cosmetic_difference():
    """Whitespace is not an edit — `tests/test_synthesis_and_metrics.py` already establishes
    it geometrically, and raw-text hashing would disagree."""
    assert ex.content_hash(PLATE) == ex.content_hash(PLATE.replace(";\n", ";\n\n"))
    assert ex.content_hash(PLATE) == ex.content_hash(PLATE + "\n# a comment")
    assert ex.content_hash(PLATE) != ex.content_hash(PLATE.replace("length=10", "length=20"))


def test_the_split_is_derived_and_the_two_sides_are_disjoint():
    assert ex.split_of_id("00" + "0" * 62) == "heldout"
    assert ex.split_of_id("ff" + "0" * 62) == "train"
    many = MANY
    for record in many:
        assert record.split == ex.split_of(record)
        assert ex.split_of(record) == ex.split_of(replace(record, split="train"))
    train = [r for r in many if ex.split_of(r) == "train"]
    heldout = [r for r in many if ex.split_of(r) != "train"]
    assert len(train) + len(heldout) == len(many)
    assert {r.id for r in train} & {r.id for r in heldout} == set()
    assert {r.before_hash for r in train} & {r.before_hash for r in heldout} == set()
    assert heldout, f"with {len(many)} records some must land in the held-out bucket"


def test_synthetic_data_cannot_enter_the_real_held_out_set():
    """CLAUDE.md: all targets are measured on a held-out real-part set."""
    record = next(r for r in MANY if ex.split_of(r) == "heldout")
    assert record.source == "synth"
    with pytest.raises(ex.DatasetError, match="synthetic record cannot enter the real held-out set"):
        ex.assign_split(record, "heldout_real")
    real = replace(record, source="real")
    assert ex.assign_split(real, "heldout_real").split == "heldout_real"
    with pytest.raises(ex.DatasetError, match="unknown split"):
        ex.assign_split(real, "test")


def test_a_split_a_caller_invents_is_refused_rather_than_stored():
    """§8: the field is "stored for readability but derived … a stored value can never
    quietly disagree". Only true if *writing* it is validated: moving a held-out record into
    `train` would move an evaluation prompt into the training set with nothing reporting it.
    """
    heldout = next(r for r in MANY if ex.split_of(r) == "heldout")
    train = next(r for r in MANY if ex.split_of(r) == "train")
    with pytest.raises(ex.DatasetError, match="disagrees with the derived split 'heldout'"):
        ex.assign_split(heldout, "train")
    with pytest.raises(ex.DatasetError, match="disagrees with the derived split 'train'"):
        ex.assign_split(train, "heldout")
    # And the same disagreement is caught on a record that reaches disk another way.
    with pytest.raises(ex.DatasetError, match="a held-out prompt stored as train is training-set"):
        ex.check_example(replace(heldout, split="train"))
    assert ex.assign_split(heldout, "heldout").split == "heldout"


def test_nothing_silently_truncates_against_the_declared_budget():
    assert ex.budget_chars(CFG) == CFG["model"]["max_ctx"] * ex.CHARS_PER_TOKEN
    record = BY_KIND["hole_pattern_change"]
    assert record.prompt_chars == max(len(ex.render_prompt(record, level=lvl)) for lvl in LEVELS)
    rendered = ex.render_example(record)
    assert rendered.count(record.target) == 1, "the completion is never clipped"
    with pytest.raises(ex.ContextOverflow, match=r"record [0-9a-f]{8}: rendered example is \d+ chars"):
        ex.render_example(record, budget=100)
    # And the budget really is enforced by the builder, not merely available to it.
    with pytest.raises(ex.ContextOverflow):
        ex.build_dataset(PAIRS, cfg={"model": {"max_ctx": 10}})


def test_malformed_records_are_refused_loudly_one_named_message_per_fault():
    record = RECORDS[0]
    with pytest.raises(ex.DatasetError, match="target is not a string"):
        ex.check_example(replace(record, target=None))
    with pytest.raises(ex.DatasetError, match="empty target"):
        ex.check_example(replace(record, target="   "))
    with pytest.raises(ex.DatasetError, match="unknown source"):
        ex.check_example(replace(record, source="borrowed"))
    with pytest.raises(ex.DatasetError, match="not one of template/vlm/human"):
        ex.check_example(replace(record, instruction_source="probably fine"))
    with pytest.raises(ex.DatasetError, match="level 'functional' is empty"):
        ex.check_example(replace(record, instruction={**record.instruction, "functional": " "}))
    with pytest.raises(ex.DatasetError, match="stored target_ops disagree"):
        ex.check_example(replace(record, edit_facts={**record.edit_facts, "target_ops": ["sketch"]}))
    with pytest.raises(ex.DatasetError, match="built for prompt template"):
        ex.check_example(replace(record, template_version="v0"))


def test_a_swapped_program_is_caught_because_the_derived_fields_are_recomputed():
    """The fields that make a record checkable — `id`, `before_hash`, `split` — are derived,
    so validating their *shape* validates nothing. Swap the prompt half and leave the stored
    hash alone and every shape check passes while `render_prompt` renders the other program
    under an id that names the original."""
    record = BY_KIND["fillet_to_chamfer"]
    other = BY_KIND["hole_pattern_change"]
    swapped = replace(record, before=other.before, valid_refs=other.valid_refs)

    assert swapped.before_hash != ex.content_hash(swapped.before)
    assert other.before in ex.render_prompt(swapped), "the swap really does reach the prompt"
    with pytest.raises(ex.DatasetError, match="is not the hash of the stored before-program"):
        ex.check_example(swapped)

    # The same for the instruction half: a re-worded sentence is a different example.
    reworded = replace(record, instruction={**record.instruction, "functional": "Delete the body."})
    with pytest.raises(ex.DatasetError, match="id is not the hash of its own content"):
        ex.check_example(reworded)


def test_a_tampered_record_cannot_survive_a_write_read_round_trip(tmp_path):
    """The refusal has to hold on a file this process did not write, which is the only place
    a hand-edited row can come from."""
    record = BY_KIND["fillet_to_chamfer"]
    row = json.loads(json.dumps({key: getattr(record, key) for key in ex.FIELDS}))
    row["before"] = BY_KIND["cylinder_to_prism"].before
    path = tmp_path / "examples.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ex.DatasetError, match="is not the hash of the stored before-program"):
        list(ex.read_examples(path))


def test_a_record_id_that_is_not_hex_is_a_dataset_error_not_a_bare_value_error():
    """CLAUDE.md: exception class names are load-bearing. A `ValueError` escaping `int(..., 16)`
    is indistinguishable from `dsl.registry.ReferenceError`, which is a different layer."""
    with pytest.raises(ex.DatasetError, match="not a hex record id"):
        ex.split_of_id("zzdeadbeef")
    with pytest.raises(ex.DatasetError, match="not a record id"):
        ex.split_of_id("a")
    assert ex.split_of_id("00" + "0" * 62) == "heldout"


def test_two_records_that_share_a_before_share_a_split_and_never_cite_each_other():
    """The reason the split is keyed on `before_hash` and not on the id, made non-vacuous:
    these two records' *ids* fall in different buckets, so an id-keyed split would put the
    same prompt on both sides of the evaluation boundary."""
    base = "sk = sketch(plane=XY, rect=[w=40, h=40]);\nbody = extrude(profile=sk, length=20);\n"
    before = base + "e1 = fillet(on=body.edge_top, radius=3);"
    twins = [
        ex.build_example(
            Pair("fillet_to_chamfer", before, base + f"e1 = chamfer(on=body.edge_top, dist={d});")
        )
        for d in (6, 1)
    ]
    first, second = twins
    assert first.before_hash == second.before_hash and first.target != second.target
    assert ex.split_of_id(first.id) != ex.split_of_id(second.id), (
        "the ids must disagree, or an id-keyed split would look correct here"
    )
    assert ex.split_of(first) == ex.split_of(second) == "train"

    # And neither may be handed the other's prompt as a worked example.
    with_shots = ex.attach_examples(twins, shots=1)
    assert [r.example_ids for r in with_shots] == [[], []]


def test_the_volume_and_iou_evidence_must_be_measurements_of_one_pair():
    """These three numbers constrain each other: |A∩B| <= min and |A∪B| >= max, so
    iou <= min/max. `as_verify_instruction` hands `after_volume` straight to
    `verify/rules.py::check`, so an impossible row grades every later model against fiction."""
    pair = PAIRS[1]
    for bad, message in (
        (replace(pair, before_volume=0.0), "not a finite positive volume"),
        (replace(pair, after_volume=-3.0), "not a finite positive volume"),
        (replace(pair, after_volume=math.nan), "not a finite positive volume"),
        (replace(pair, before_volume="1000"), "before_volume is not a number"),
        (replace(pair, iou=1.0), r"outside \[0, 1\)"),
        (replace(pair, iou=-0.1), r"outside \[0, 1\)"),
        (replace(pair, iou=math.nan), r"outside \[0, 1\)"),
        (replace(pair, iou="0.8"), "iou is not a number"),
        (replace(pair, before_volume=1000.0, after_volume=1.0, iou=0.9), "exceeds min/max volume"),
    ):
        with pytest.raises(ex.DatasetError, match=message):
            ex.build_example(bad)
    # The bound is tight, not slack: one solid containing the other is iou == min/max exactly.
    assert ex.build_example(replace(pair, before_volume=1000.0, after_volume=800.0, iou=0.8)).iou == 0.8


def test_a_caller_supplied_sentence_cannot_be_labelled_template():
    """`template` means "rendered by instruction-templates/v1 and true by construction". A
    sentence that came from somewhere else may say anything at all, and labelling it
    `template` would let unverified text count as ground truth (§8)."""
    lie = {level: "Delete the body entirely." + " " * i for i, level in enumerate(LEVELS)}
    with pytest.raises(ex.DatasetError, match="supplied by the caller"):
        ex.build_example(PAIRS[0], instruction=lie, instruction_source="template")
    labelled = ex.build_example(PAIRS[0], instruction=lie, instruction_source="human")
    assert labelled.instruction_source == "human"
    assert labelled.id != RECORDS[0].id


def test_an_instruction_of_invisible_characters_is_empty():
    """U+200B and U+2060 are category Cf, not whitespace: `"\\u200b".isspace()` is False, so
    `.strip()` alone accepts a sentence that renders a blank `<<<INSTRUCTION>>>` body and
    defeats §2's "absence is a named state"."""
    assert not "\u200b".isspace(), "the premise: this is why .strip() was not enough"
    invisible = dict.fromkeys(LEVELS, "\u200b\u2060 \u200b")
    with pytest.raises(ex.DatasetError, match="instruction is missing the level"):
        ex.build_example(PAIRS[0], instruction=invisible, instruction_source="vlm")
    with pytest.raises(ex.DatasetError, match="level 'functional' is empty"):
        ex.check_example(replace(RECORDS[0], instruction={**RECORDS[0].instruction, "functional": "\u2060"}))
    # Real text that merely contains a joiner is still text.
    ex.check_example(RECORDS[0])


def test_the_length_surrogate_is_not_optimistic_about_non_ascii(tmp_path):
    """Decision D4 makes instruction text data and §6 supports a non-ASCII sentence, but
    `CHARS_PER_TOKEN = 3` is an ASCII figure — a subword tokenizer emits roughly one token
    per Hangul character. Counting those at 1 char each let a record pass a 1024-token
    budget while costing about 1.46x that."""
    ascii_text = "a" * 300
    assert ex.surrogate_chars(ascii_text) == 300
    assert ex.surrogate_chars("한" * 300) == 300 * ex.CHARS_PER_TOKEN
    assert ex.surrogate_chars("한a") == ex.CHARS_PER_TOKEN + 1

    record = ex.build_example(
        PAIRS[0],
        instruction={**RECORDS[0].instruction, "functional": "둥근 " * 300},
        instruction_source="vlm",
    )
    rendered = ex.render_example(record, level="functional")
    assert len(rendered) < ex.surrogate_chars(rendered), "the fixture must actually be non-ASCII"
    with pytest.raises(ex.ContextOverflow, match=r"non-ASCII counted at 3x"):
        ex.render_example(record, level="functional", budget=len(rendered))
    assert ex.budget_chars(CFG) == CFG["model"]["max_ctx"] * ex.CHARS_PER_TOKEN


def test_prompt_chars_is_the_worst_case_for_every_record_not_only_the_first():
    """The record carries three instructions, so one number can only honestly be the longest
    — and quoting the default level's length would understate two thirds of the file."""
    assert len(MANY) > 3
    for record in MANY:
        assert record.prompt_chars == max(len(ex.render_prompt(record, level=lvl)) for lvl in LEVELS)
    understated = [r for r in MANY if len(ex.render_prompt(r, level=ex.DEFAULT_LEVEL)) < r.prompt_chars]
    assert understated, "some record's longest level must not be the default, or this proves nothing"


def test_a_few_shot_block_is_rendered_at_the_level_being_asked_for():
    """A prompt whose exemplar is written at a different abstraction level than the live
    instruction teaches the model that the level marker means nothing."""
    cited = next(r for r in MANY_SHOTS if r.example_ids)
    for level in LEVELS:
        prompt = ex.render_prompt(cited, level=level, pool=MANY_POOL)
        markers = [line for line in prompt.splitlines() if line.startswith("<<<INSTRUCTION")]
        assert markers == [f"<<<INSTRUCTION level={level}>>>"] * (len(cited.example_ids) + 1)
        for example_id in cited.example_ids:
            assert MANY_POOL[example_id].instruction[level] in prompt


def test_a_builder_bug_surfaces_rather_than_being_filtered_as_a_rejection():
    """Only parse, reference and unrecognised-edit failures count as "this pair was refused".
    Anything else is a bug here, and swallowing it would report a shortfall, not a traceback."""
    with pytest.raises(Exception) as excinfo:  # noqa: B017 — the type is the assertion
        ex.build_dataset([Pair("probe", PLATE, b"not a program")])  # type: ignore[arg-type]
    from dsl.compiler import CompileError

    assert type(excinfo.value) is ex.DatasetError
    assert not issubclass(ex.DatasetError, (ParseError, ReferenceError, CompileError)), (
        "a malformed record is not a DSL failure and must not be charged to a DSL layer"
    )
    assert "target is not a string" in str(excinfo.value)


def test_a_dangling_reference_in_the_target_is_refused():
    with pytest.raises(ReferenceError, match="dangling reference: nope"):
        ex.build_example(Pair("probe", PLATE, "body = extrude(profile=nope, length=10);"))
    with pytest.raises(ParseError):
        ex.build_example(Pair("probe", PLATE, "b = extrude(profile=sk, length=10;"))


def test_every_offered_pair_is_either_built_or_reported():
    """ "Not dropped silently" is only checkable if the refusals are returned."""
    offered = [*PAIRS, Pair("probe", PLATE, PLATE + "\nedit(target=b, set=length, value=250);")]
    built, refused = ex.build_dataset(offered)
    assert len(built) + len(refused) == len(offered)
    assert [r.kind for r in refused] == ["probe"]
    assert "InstructionUnavailable" in refused[0].reason
    assert {r.kind for r in built} == {p.kind for p in PAIRS}


def test_the_dataset_is_reproducible_from_a_fixed_seed():
    """A dataset nobody can regenerate is not evidence of anything."""
    from dataclasses import asdict

    first = [asdict(r) for r in ex.attach_examples(MANY, shots=2, seed=42)]
    second = [asdict(r) for r in ex.attach_examples(MANY, shots=2, seed=42)]
    other = [asdict(r) for r in ex.attach_examples(MANY, shots=2, seed=43)]
    assert first == second
    assert [r["example_ids"] for r in first] != [r["example_ids"] for r in other]


# --- the file on disk ---------------------------------------------------------------


def test_the_jsonl_is_the_declared_schema_and_round_trips(tmp_path):
    path = tmp_path / "examples.jsonl"
    written = ex.write_examples(RECORDS, path)
    assert written == len(RECORDS)

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert set(rows[0]) == set(ex.FIELDS)
    assert [row["id"] for row in rows] == [r.id for r in RECORDS], "order is deterministic"
    assert rows[0]["iou"] == pytest.approx(RECORDS[0].iou)

    read_back = list(ex.read_examples(path))
    assert read_back == RECORDS


def test_a_record_built_for_another_template_is_refused_rather_than_adapted(tmp_path):
    path = tmp_path / "examples.jsonl"
    ex.write_examples(RECORDS[:1], path)
    row = json.loads(path.read_text(encoding="utf-8"))
    row["template_version"] = "v0"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ex.DatasetError, match="unknown prompt template version"):
        list(ex.read_examples(path))

    row = json.loads(json.dumps({key: getattr(RECORDS[0], key) for key in ex.FIELDS}))
    del row["instruction"]
    with pytest.raises(ex.DatasetError, match="missing field 'instruction'"):
        ex.example_from_row(row)


def test_a_duplicate_id_writes_one_line(tmp_path):
    path = tmp_path / "examples.jsonl"
    assert ex.write_examples([RECORDS[0], RECORDS[0]], path) == 1
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_non_ascii_instruction_text_survives_the_round_trip(tmp_path):
    """Instruction text is data, not code (decision D4): a VLM- or human-authored sentence in
    another language must round-trip unchanged, and must be labelled so it can be excluded
    from any target metric."""
    record = ex.build_example(
        PAIRS[0],
        instruction={**RECORDS[0].instruction, "functional": "둥근 몸통을 사각으로 바꾸세요."},
        instruction_source="vlm",
    )
    assert record.instruction["functional"] == "둥근 몸통을 사각으로 바꾸세요."
    assert record.id != RECORDS[0].id, "a different sentence is a different training example"
    path = tmp_path / "examples.jsonl"
    ex.write_examples([record], path)
    raw = path.read_text(encoding="utf-8")
    assert "둥근 몸통을 사각으로 바꾸세요." in raw, "ensure_ascii=False must be preserved"
    assert list(ex.read_examples(path))[0].instruction["functional"] == "둥근 몸통을 사각으로 바꾸세요."


def test_the_cli_path_writes_both_files(tmp_path):
    pairs_path = tmp_path / "pairs.jsonl"
    rows = [
        {
            "kind": p.kind,
            "before": p.before,
            "after": p.after,
            "before_volume": p.before_volume,
            "after_volume": p.after_volume,
            "iou": p.iou,
        }
        for p in PAIRS
    ]
    rows.append(
        {
            "kind": "probe",
            "before": PLATE,
            "after": PLATE + "\nedit(target=b, set=length, value=250);",
            "before_volume": 1.0,
            "after_volume": 1.0,
            "iou": 0.5,
        }
    )
    pairs_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    written, pending = ex.build_from_pairs(pairs_path, tmp_path)
    assert (written, pending) == (3, 1)
    assert len(list(ex.read_examples(tmp_path / "examples.jsonl"))) == 3
    pending_rows = [
        json.loads(line) for line in (tmp_path / "pending_vlm.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["kind"] for row in pending_rows] == ["probe"]


def test_the_trainer_only_needs_prompt_and_target():
    pairs = list(ex.iter_prompt_target(RECORDS, level="operation"))
    assert len(pairs) == len(RECORDS)
    for (prompt, target), record in zip(pairs, RECORDS, strict=True):
        assert prompt.endswith("<<<EDIT>>>\n")
        assert extract_completion(prompt + target) == record.target


# --- the kernel half ----------------------------------------------------------------


@needs_kernel
def test_every_stored_target_still_compiles_to_a_valid_solid():
    """The dataset-level restatement of the synthesis filter, so a hand-edited row cannot
    bypass it."""
    from data.synth.synthesize import generate

    records = [ex.build_example(pair) for pair in generate(3, seed=5)]
    assert len(records) == 3
    for record in records:
        assert _build(record.target).isValid()
        assert _build(record.before).isValid()


@needs_kernel
def test_the_recorded_evidence_is_recomputable_not_merely_stored():
    from data.synth.synthesize import generate
    from eval.metrics import iou

    for pair in generate(3, seed=5):
        record = ex.build_example(pair)
        before_solid, after_solid = _build(record.before), _build(record.target)
        assert before_solid.Volume == pytest.approx(record.before_volume)
        assert after_solid.Volume == pytest.approx(record.after_volume)
        assert iou(before_solid, after_solid) == pytest.approx(record.iou)
        assert record.iou < 0.9999


@needs_kernel
def test_the_expectation_is_read_through_the_real_consumer():
    """`expected_volume` is stored under the key `verify/rules.py::check` reads, so the
    adapter is a filter and not a translation — assert it through `check` itself."""
    from data.synth.synthesize import generate
    from verify import rules

    record = ex.build_example(next(iter(generate(1, seed=5))))
    solid = _build(record.target)

    passing = rules.check(solid, ex.as_verify_instruction(record, "parameter"), CFG)
    assert passing.ok, passing.violations
    assert passing.measurements["volume"] == pytest.approx(record.after_volume)

    doubled = {**ex.as_verify_instruction(record, "parameter"), "expected_volume": record.after_volume * 2}
    failing = rules.check(solid, doubled, CFG)
    assert not failing.ok
    assert "tolerance" in failing.violations[0]

    # The functional level states no dimension, so it must not be graded on one.
    functional = rules.check(solid, ex.as_verify_instruction(record, "functional"), CFG)
    assert "volume" not in functional.measurements


@needs_kernel
def test_a_direction_word_matches_the_measured_sign():
    """The functional sentence says "more holes"; more holes means less material. The word is
    only allowed to agree with what the kernel measured."""
    from data.synth.synthesize import generate

    seen = 0
    for pair in generate(9, seed=3):
        record = ex.build_example(pair)
        if record.kind != "hole_pattern_change":
            continue
        seen += 1
        facts = record.edit_facts
        more_holes = facts["after_count"] > facts["before_count"]
        assert ("more" in record.instruction["functional"]) == more_holes
        assert (record.after_volume < record.before_volume) == more_holes
    assert seen, "the fixture must contain at least one hole-pattern pair"


def _build(source: str):
    from dsl.compiler import FreeCADBackend, compile_program

    backend = FreeCADBackend()
    try:
        return compile_program(parse(source), backend)
    finally:
        backend.close()
