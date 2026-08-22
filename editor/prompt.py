"""
The prompt envelope for DSL v1 edits and repairs (docs/prompt-template.md §1-§5).

`dsl/grammar.md` is frozen and says nothing about prompts, so the envelope is a new
decision and it is written down in `docs/prompt-template.md`. This module is the single
renderer for it: the inference path (`editor/infer.py`) and the training-data path
(`data/synth/examples.py`) both import from here, so the two cannot drift into disagreeing
about what a prompt is — the failure `editor/infer.py`'s original TODO warned about.

Why `<<<NAME>>>` and not markdown headers or fences (docs/prompt-template.md §1): `<` is a
MISMATCH character for `dsl/parser.py::_TOKEN_RE`, and the only ways a parseable program can
contain one at all are inside a comment (`#` first) or a string literal (`"` first) — both of
which put another character ahead of it on the line. So no line of a parseable DSL program
begins with `<` at column 0, and a whole-line, column-0 marker cannot collide with DSL
content. A `#`-prefixed header would collide: grammar.md §3 and §7 both show programs whose
first line starts with `#`.

`PromptError` is deliberately not `ParseError`. CLAUDE.md records that exception class names
are load-bearing and that `ParseError` counts against the parse-rate metric; an envelope
failure is a decoding problem, not a DSL syntax failure, and charging it to parse-rate would
misattribute it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from dsl.ast import NEW_OP_REQUIRED_ARGS
from dsl.registry import OP_ROLES

TEMPLATE_VERSION = "v1"

#: The three abstraction levels `data/instruct/generate.py` promises, and the exact keys
#: `config/default.yaml`'s `operating.tiers` routes on. Kept identical so tier routing is a
#: dict lookup rather than a mapping table that can drift.
LEVELS = ("parameter", "operation", "functional")

MARKER_PREFIX = "<<<"
COMPLETION_BEGIN = "<<<EDIT>>>"
COMPLETION_END_LINE = "<<<END>>>"
COMPLETION_END = COMPLETION_END_LINE + "\n"
NONE_BODY = "<<<NONE>>>"

#: The whole marker vocabulary (docs/prompt-template.md §2). Adding a thirteenth name is a
#: spec change with a version bump, not an implementation detail.
MARKER_NAMES = frozenset(
    {
        "TASK",
        "OPS",
        "EXAMPLES",
        "EXAMPLE",
        "INSTRUCTION",
        "CONTEXT",
        "REFS",
        "EDIT",
        "REJECTED",
        "FEEDBACK",
        "END",
        "NONE",
    }
)

MARKER_RE = re.compile(r"^<<<[A-Z][A-Z0-9_]*(?: [a-z][a-z0-9_]*=[A-Za-z0-9_.]+)*>>>$")


class PromptError(Exception):
    """The envelope could not be rendered or could not be read back.

    Distinct from `ParseError` on purpose: a truncated completion still parses, so charging
    this to the parse-rate metric would blame the grammar for a decoding failure.
    """


TASK_EDIT = """You are editing a CAD part written in DSL v1.
Read the program in <<<CONTEXT>>> and apply the change described in <<<INSTRUCTION>>>.
Write the complete edited program after <<<EDIT>>>, then a line containing only <<<END>>>.
Rules:
- Output DSL v1 only: no prose, no comments, no code fences.
- Output the whole program, not a diff and not only the changed statements.
- Use only the operations in <<<OPS>>>. roles= are the derived names an operation
  exposes; requires= are the args a statement is rejected without.
- Name geometry symbolically (body.face_top), never by coordinates.
- Only the references in <<<REFS>>> are guaranteed to resolve; <<<NONE>>> there means
  no list was supplied, not that none exist.
- Change an argument of an existing statement with edit(...). Change the operation
  itself with replace(...), which re-binds downstream references."""

TASK_REPAIR = """You are repairing a CAD part written in DSL v1.
The program in <<<REJECTED>>> was produced for the change in <<<INSTRUCTION>>> and was
rejected by the verification loop for the reasons in <<<FEEDBACK>>>.
Write a corrected complete program after <<<EDIT>>>, then a line containing only <<<END>>>.
Rules:
- Output DSL v1 only: no prose, no comments, no code fences.
- Output the whole program, not a diff.
- Use only the operations in <<<OPS>>>.
- Fix every reason in <<<FEEDBACK>>>. Change nothing else."""

# What the two closed sets cannot describe, with its citation (grammar.md §4.1 and §5).
# `edit` is in neither `OP_ROLES` nor `NEW_OP_REQUIRED_ARGS`; `replace`/`pattern`/`mirror`
# expose whatever the feature they act on exposes, which is not a fixed role set. This is
# the only hand-written part of the card. `tests/test_prompt_and_examples.py` checks the
# card's op set *and* `edit`'s required args against the frozen grammar's own tables, so
# neither can go stale unnoticed; the `roles=inherited` claim for the other three is prose
# in grammar §5 ("inherits", "each instance carries") and is asserted against the literal
# op set rather than parsed out of it.
#
# Known and out of scope here: `dsl/ast.py::NEW_OP_REQUIRED_ARGS` has no `edit` entry, so
# `edit(target=b);` parses and resolves even though grammar §4.1 lists `set` and `value` as
# key args. This card states the grammar's requirement, which is the stricter and correct
# thing to teach; closing the gap belongs in `dsl/`, which is frozen for this work.
_GRAMMAR_SUPPLEMENT_REQUIRES: dict[str, set[str]] = {"edit": {"target", "set", "value"}}
_GRAMMAR_SUPPLEMENT_ROLES_INHERITED = frozenset({"replace", "pattern", "mirror"})


def _marker(name: str, **attrs: str) -> str:
    if name not in MARKER_NAMES:
        raise PromptError(f"{name!r} is not one of the twelve marker names")
    line = "<<<" + name + "".join(f" {key}={value}" for key, value in attrs.items()) + ">>>"
    if not MARKER_RE.match(line):
        raise PromptError(f"marker attributes do not fit the marker grammar: {line!r}")
    return line


def ops_card() -> str:
    """The operation card, derived from the closed sets rather than hand-copied.

    CLAUDE.md makes `dsl/registry.py`'s closed sets a sync invariant with grammar.md §5. A
    hand-written card here would be a third copy of a frozen spec, free to drift from both.
    `requires=` means exactly "the args `dsl/ast.py::validate_new_op` rejects the statement
    without", so `requires=none` on a base op is true rather than a lie by omission.
    """
    ops = set(OP_ROLES) | set(NEW_OP_REQUIRED_ARGS) | set(_GRAMMAR_SUPPLEMENT_REQUIRES)
    lines = []
    for op in sorted(ops):
        if op in _GRAMMAR_SUPPLEMENT_ROLES_INHERITED:
            roles = "inherited"
        else:
            roles = ",".join(sorted(OP_ROLES.get(op, set()))) or "none"
        required = NEW_OP_REQUIRED_ARGS.get(op) or _GRAMMAR_SUPPLEMENT_REQUIRES.get(op) or set()
        requires = ",".join(sorted(required)) or "none"
        lines.append(f"{op} roles={roles} requires={requires}")
    return "\n".join(lines)


def refuse_markers(text: str, *, what: str) -> None:
    """Refuse a body that carries the envelope's own alphabet.

    `<<<` cannot occur in a parseable DSL program except inside a comment or a string, and
    both of those are places where letting the model's own output redefine the frame is
    worse than refusing. Refusal is the declared collision policy (docs/prompt-template.md
    §1, decision D2) — the alternative, escaping, would make the model transform its own
    program to fit the envelope, which is exactly what §7 argues against.
    """
    if MARKER_PREFIX in text:
        raise PromptError(f"the envelope delimiter '{MARKER_PREFIX}' appears inside the {what}")


def _section(marker: str, body: str) -> str:
    """One section: the marker line, then a body that always ends in exactly one newline.

    An empty body renders `<<<NONE>>>`, never a missing section: the token sequence the model
    sees has a fixed shape whether or not the caller had anything to put here.
    """
    text = body.strip("\n")
    if not text.strip():
        text = NONE_BODY
    return marker + "\n" + text + "\n"


def as_instruction(instruction: str | dict) -> dict:
    """Normalise the instruction to the dict shape both prompt kinds take.

    `edit_once` used to type this `str` while `build_repair_prompt` typed it `dict` and
    `verify/rules.py` reads a dict. Widening here is back-compatible and lets a caller
    supply `level`.
    """
    if isinstance(instruction, str):
        instruction = {"text": instruction}
    if not isinstance(instruction, dict):
        raise PromptError(f"instruction must be a str or a dict, got {type(instruction).__name__}")
    text = instruction.get("text")
    if not isinstance(text, str) or not text.strip():
        raise PromptError("instruction has no non-empty 'text'")
    refuse_markers(text, what="instruction")
    return instruction


def _level_of(instruction: dict) -> str:
    level = instruction.get("level")
    if level is None:
        return "unspecified"
    if level not in LEVELS:
        raise PromptError(f"unknown instruction level {level!r}; expected one of {list(LEVELS)}")
    return str(level)


def _refs_body(valid_refs: Sequence[str] | None) -> str:
    """`None` ("not computed") and `[]` ("computed, empty") both render `<<<NONE>>>`.

    To the model they are the same instruction — the TASK rules say a `<<<NONE>>>` here means
    no list was supplied. The distinction is preserved in the training record's `valid_refs`,
    not in the prompt.
    """
    if not valid_refs:
        return ""
    return "\n".join(valid_refs)


def render_example_block(
    instruction: str | dict,
    context: str,
    completion: str,
    *,
    strategy_name: str,
    valid_refs: Sequence[str] | None = None,
) -> str:
    """One few-shot block: the live sequence plus its completion — the task, written twice.

    The block reuses the outer marker names on purpose. It stays unambiguous because
    `<<<EXAMPLE>>>` is the only opener and a block runs to and including its `<<<END>>>`, so
    no `EXAMPLES_END` marker is needed and none is added.
    """
    instruction = as_instruction(instruction)
    for body, what in ((context, "context"), (completion, "completion")):
        refuse_markers(body, what=what)
    return (
        _marker("EXAMPLE")
        + "\n"
        + _section(_marker("INSTRUCTION", level=_level_of(instruction)), instruction["text"])
        + _section(_marker("CONTEXT", strategy=strategy_name), context)
        + _section(_marker("REFS"), _refs_body(valid_refs))
        + _marker("EDIT")
        + "\n"
        + completion.rstrip("\n")
        + "\n"
        + COMPLETION_END
    )


def render_edit_prompt(
    instruction: str | dict,
    context: str,
    *,
    strategy_name: str,
    examples: Sequence[str] = (),
    valid_refs: Sequence[str] | None = None,
) -> str:
    """Render the edit envelope (docs/prompt-template.md §3).

    `strategy_name` is a required keyword with no default: RQ2 compares three context
    strategies, and it must be impossible to render a prompt without declaring which arm of
    that experiment produced it. Two prompts for the same edit under two strategies then
    differ in exactly two spans — the CONTEXT marker attribute and the CONTEXT body.

    `expected_volume` / `expected_bbox` are deliberately not rendered even when the caller
    passes them: they are `verify/rules.py`'s inputs, and a target volume in the prompt would
    let a model satisfy the rule stage by emitting geometry of the right size without
    performing the instructed edit.
    """
    instruction = as_instruction(instruction)
    if not isinstance(strategy_name, str) or not strategy_name:
        raise PromptError("strategy_name is required: an RQ2 prompt must declare its context strategy")
    refuse_markers(context, what="context")
    return (
        _section(_marker("TASK", kind="edit", template=TEMPLATE_VERSION), TASK_EDIT)
        + _section(_marker("OPS"), ops_card())
        + _section(_marker("EXAMPLES"), "".join(examples))
        + _section(_marker("INSTRUCTION", level=_level_of(instruction)), instruction["text"])
        + _section(_marker("CONTEXT", strategy=strategy_name), context)
        + _section(_marker("REFS"), _refs_body(valid_refs))
        + _marker("EDIT")
        + "\n"
    )


def render_repair_prompt(dsl: str, instruction: str | dict, feedback: str) -> str:
    """Render the repair envelope (docs/prompt-template.md §4).

    No EXAMPLES, no CONTEXT and no REFS, each for its own reason: retrieval keyed on the
    instruction returns the examples the failed attempt already saw; the rejected program is
    the context and is quoted verbatim; and `EditBackend.repair(dsl, instruction, feedback)`
    has no channel to supply refs, while synthesising them from a program the kernel refused
    would mean refs that may be meaningless.

    `feedback` is inserted verbatim, header and all. `verify/repair.py::feedback` already
    owns the reader-facing formatting and the stage names in it (`kernel:`, `rules:`) are
    what tell the model which part of its program to change; re-wording here would create a
    second, divergent phrasing of the same rejection.
    """
    instruction = as_instruction(instruction)
    refuse_markers(dsl, what="rejected program")
    refuse_markers(feedback, what="feedback")
    return (
        _section(_marker("TASK", kind="repair", template=TEMPLATE_VERSION), TASK_REPAIR)
        + _section(_marker("OPS"), ops_card())
        + _section(_marker("INSTRUCTION", level=_level_of(instruction)), instruction["text"])
        + _section(_marker("REJECTED"), dsl)
        + _section(_marker("FEEDBACK"), feedback)
        + _marker("EDIT")
        + "\n"
    )


def training_target(target: str) -> str:
    """The supervised span: the program, then the stop marker on its own line.

    The marker is *trained*, not merely enforced at decode time, because a truncated DSL
    program still parses — dropping the last statement of a grammar.md §7 chain yields a
    program the kernel builds, just not the edit that was asked for. Without a mandatory
    terminator, truncation is indistinguishable from a smaller edit and would be scored as a
    wrong edit rather than an incomplete generation.
    """
    refuse_markers(target, what="target")
    return target.rstrip("\n") + "\n" + COMPLETION_END


def extract_completion(text: str) -> str:
    """Pull the program back out of a completion (docs/prompt-template.md §5).

    Accepts either a bare completion or a full rendered sequence: when `<<<EDIT>>>` lines are
    present only the span after the **last** one is considered, so a decode that echoes its
    prompt (few-shot blocks included) is handled the same as one that does not.

    Tolerance is exactly one thing — surrounding blank lines — and nothing else. No fence
    stripping, no prose skipping, no "take the longest code-looking span": tolerant
    extraction hides a train/infer mismatch instead of reporting it.

    Lines are split with `str.splitlines`, the same call `dsl/parser.py::_tokenize` makes.
    `text.split("\\n")` disagrees with it on every other line terminator a decoder can emit —
    a CRLF decode leaves `<<<END>>>\\r`, which never equals `<<<END>>>`, and the refusal
    would say "truncated" about a completion that is whole; a U+2028 decode goes the other
    way and hides the marker *inside* a line, so the envelope's own text is handed to the
    parser and the envelope fault is charged to `ParseError` and thus to parse-rate. Both
    are misattributions of a well-formed program, which is the one thing this module exists
    to prevent.
    """
    lines = text.splitlines()
    for index in range(len(lines) - 1, -1, -1):
        if lines[index] == COMPLETION_BEGIN:
            lines = lines[index + 1 :]
            break

    try:
        end = lines.index(COMPLETION_END_LINE)
    except ValueError:
        raise PromptError(
            f"completion is not terminated by {COMPLETION_END_LINE}; it may have been truncated"
        ) from None

    body = lines[:end]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    reopened = [line for line in body if line.startswith(MARKER_PREFIX)]
    if reopened:
        raise PromptError(f"the completion re-opened the envelope at {reopened[0]!r}")
    if not body:
        raise PromptError("the completion is empty")
    return "\n".join(body)


def stop_sequences() -> list[str]:
    """What a decoder should stop on: the trained marker, plus a defensive second stop."""
    return [COMPLETION_END_LINE, "\n" + MARKER_PREFIX]
