"""
The training-example record: a kernel-verified pair joined to an instruction and a prompt.

An `EditPair` (data/synth/synthesize.py) is evidence that a *program builds*. A
`TrainingExample` is evidence that a *specific sentence maps to that program*. The join is
made by reading the numbers out of the two DSL programs themselves (data/synth/instructions.py)
and rendering both halves through the one prompt renderer the inference path uses
(editor/prompt.py), so the record is self-checking without a kernel: its central invariant —
every training target parses and every reference in it resolves — runs on the CI path that has
no FreeCAD.

The four decisions this record depends on are written down in `docs/prompt-template.md`:
target mode (§3, the whole edited program), the delimiter and its collision policy (§1, refuse),
the torch-free length surrogate (§9), and the instruction language (§6). `dsl/grammar.md` is
frozen and silent on all four, which is why they live in a new document rather than in it.

`EditPair` itself is untouched and `pairs.jsonl` keeps exactly the six keys it had: the record
is a separate file built from a pair, so every existing consumer keeps working.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

from data.synth.instructions import (
    INSTRUCTION_TEMPLATE_VERSION,
    LEVELS,
    InstructionUnavailable,
    diff_programs,
    pins_dimensions,
    render_instructions,
)
from dsl.ast import OpCall, Program, Quantity, Ref
from dsl.parser import ParseError, parse
from dsl.registry import ReferenceError, ReferenceRegistry
from editor.context.strategies import ContextStrategy, CurrentOnly
from editor.prompt import (
    TEMPLATE_VERSION,
    PromptError,
    refuse_markers,
    render_edit_prompt,
    render_example_block,
    training_target,
)

SCHEMA_VERSION = "train-example/v1"

#: docs/prompt-template.md §3 decision D1. The target is the whole edited program, never a
#: diff, because `verify/repair.py::run` compiles the model's own output directly — anything
#: else would need an unspecified splice step, and a splice is where re-binding breaks.
TARGET_MODE = "full_program"

#: docs/prompt-template.md §9 decision D3. A torch-free surrogate for the real tokenizer,
#: which is not installed here. TODO(M3): re-validate this factor against the actual
#: `model.base` tokenizer on the GPU host before any claim that a record fits `max_ctx`;
#: what is checked here is the surrogate, not true token length.
CHARS_PER_TOKEN = 3

#: Records whose id falls in the low bucket are held out. Derived from the content hash, so
#: the split is a function of the data and not of the order it was generated in.
HELDOUT_BUCKET = 26  # of 256, i.e. ~10%

DEFAULT_LEVEL = "operation"

FIELDS = (
    "id",
    "source",
    "kind",
    "before",
    "target",
    "target_mode",
    "edit_facts",
    "instruction",
    "instruction_source",
    "before_volume",
    "after_volume",
    "iou",
    "valid_refs",
    "example_ids",
    "split",
    "before_hash",
    "template_version",
    "prompt_chars",
)

SOURCES = ("synth", "real")
INSTRUCTION_SOURCES = ("template", "vlm", "human")
SPLITS = ("train", "heldout", "heldout_real")


class DatasetError(ValueError):
    """A record is not fit to be built, written, or read back.

    A distinct class per layer, as with `ParseError` / `ReferenceError` / `CompileError`:
    those are counted per-layer by the metrics, and a malformed *record* is not a DSL
    failure and must not be charged to parse-rate.
    """


class ContextOverflow(DatasetError):
    """A rendered example is longer than the declared budget.

    A refusal that names the record and both lengths — never a right-trim. Silently
    truncating would move the supervised span without anything reporting it.
    """


@dataclass(frozen=True)
class TrainingExample:
    """One (prompt, target) supervision pair with the evidence behind both halves."""

    id: str
    source: str
    kind: str
    before: str
    target: str
    target_mode: str
    edit_facts: dict[str, Any]
    instruction: dict[str, Any]
    instruction_source: str
    before_volume: float
    after_volume: float
    iou: float
    valid_refs: list[str]
    example_ids: list[str]
    split: str
    before_hash: str
    template_version: str
    prompt_chars: int


@dataclass(frozen=True)
class Refusal:
    """A pair that was offered and not written, with the reason it was not.

    Kept and returned rather than logged away, so "nothing was dropped silently" is
    something a caller can assert: built + refused == offered.
    """

    kind: str
    reason: str


# --- canonical text and hashing ----------------------------------------------------


def _ast_key(value: Any) -> Any:
    if isinstance(value, Quantity):
        return ["q", value.value, value.unit]
    if isinstance(value, Ref):
        return ["r", str(value)]
    if isinstance(value, OpCall):
        return ["o", value.op, {k: _ast_key(v) for k, v in sorted(value.args.items())}]
    if isinstance(value, dict):
        return {k: _ast_key(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_ast_key(item) for item in value]
    return value


def program_projection(program: Program) -> list[Any]:
    return [
        [st.name, st.op, {k: _ast_key(v) for k, v in sorted(st.args.items())}] for st in program.statements
    ]


def content_hash(source: str) -> str:
    """Hash the parsed program, not its text.

    Raw-text hashing under-detects: `tests/test_synthesis_and_metrics.py` already establishes
    that whitespace is not an edit, so `PLATE` and `PLATE.replace(";\\n", ";\\n\\n")` must
    collide here, while a changed dimension must not.
    """
    projection = program_projection(parse(source))
    payload = json.dumps(projection, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _identity(
    *, source: str, kind: str, before: str, target: str, instruction: dict, instruction_source: str
) -> dict[str, Any]:
    """The fields that make a record *this* record.

    Deliberately excludes `id` (it is the hash of this), and excludes `split`,
    `example_ids` and `prompt_chars`, which are assigned after identity is fixed — a record
    whose few-shot neighbours changed is still the same example.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "kind": kind,
        "target_mode": TARGET_MODE,
        "before_hash": content_hash(before),
        "target_hash": content_hash(target),
        "instruction": {level: instruction[level] for level in LEVELS},
        "instruction_source": instruction_source,
        "template_version": TEMPLATE_VERSION,
        "instruction_template_version": INSTRUCTION_TEMPLATE_VERSION,
    }


def canonical_json(record: TrainingExample) -> str:
    """The exact bytes `record.id` is the sha256 of."""
    payload = _identity(
        source=record.source,
        kind=record.kind,
        before=record.before,
        target=record.target,
        instruction=record.instruction,
        instruction_source=record.instruction_source,
    )
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# --- splits ------------------------------------------------------------------------


def split_of_id(record_id: str) -> str:
    """The bucket alone: `heldout` or `train`, from the first byte of a content hash.

    A non-hex id is a `DatasetError` like every other malformed-record fault, not the bare
    `ValueError` `int(..., 16)` raises: CLAUDE.md makes exception class names load-bearing,
    and a `ValueError` escaping from here is indistinguishable from `dsl.registry`'s
    `ReferenceError`, which is counted against a different layer.
    """
    if not isinstance(record_id, str) or len(record_id) < 2:
        raise DatasetError(f"not a record id: {record_id!r}")
    try:
        first_byte = int(record_id[:2], 16)
    except ValueError as exc:
        raise DatasetError(f"not a hex record id: {record_id!r}") from exc
    return "heldout" if first_byte < HELDOUT_BUCKET else "train"


def split_of(record: TrainingExample) -> str:
    """Derived from the record — never read back out of the stored field.

    Keyed on `before_hash`, the *prompt* half, not on the record id. Two records that share a
    `before` can then never land on opposite sides, which is the leakage a split keyed on the
    whole record would allow: the model would have seen the evaluation prompt in training
    under a different target.

    CLAUDE.md is explicit that synthetic data does not count toward any target metric and
    that targets are measured on held-out real parts, so the real-part bucket has its own
    name and `assign_split` refuses to put a synthetic record in it.
    """
    bucket = split_of_id(record.before_hash)
    if bucket == "train":
        return "train"
    return "heldout_real" if record.source == "real" else "heldout"


def assign_split(record: TrainingExample, split: str) -> TrainingExample:
    """Store a split, refusing any value that is not the one `split_of` derives.

    docs/prompt-template.md §8 says the stored field exists "for readability but is
    **derived** … a stored value can never quietly disagree". That is only true if writing
    the field is validated too: a caller who could move a held-out record into `train` would
    move an evaluation prompt into the training set with nothing reporting it.
    """
    if split not in SPLITS:
        raise DatasetError(f"unknown split {split!r}; expected one of {list(SPLITS)}")
    if split == "heldout_real" and record.source != "real":
        raise DatasetError(
            f"a synthetic record cannot enter the real held-out set: {record.id[:8]} is "
            f"source={record.source!r}, and every target metric is measured on real parts only"
        )
    derived = split_of(record)
    if split != derived:
        raise DatasetError(
            f"record {record.id[:8]}: split {split!r} disagrees with the derived split "
            f"{derived!r}; the split is a function of before_hash and source, not a field a "
            "caller may set"
        )
    return replace(record, split=split)


# --- building ----------------------------------------------------------------------


def _field(pair: Any, name: str) -> Any:
    if isinstance(pair, Mapping):
        if name not in pair:
            raise DatasetError(f"missing field {name!r}")
        return pair[name]
    value = getattr(pair, name, _MISSING)
    if value is _MISSING:
        raise DatasetError(f"missing field {name!r}")
    return value


_MISSING = object()


def _positive(value: Any, name: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise DatasetError(f"{name} is not a number: {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise DatasetError(f"{name} is not a finite positive volume: {number!r}")
    return number


def _is_blank(text: Any) -> bool:
    """Whether a string carries no readable character.

    `str.strip()` alone is not enough: U+200B ZERO WIDTH SPACE and U+2060 WORD JOINER are
    category `Cf`, not whitespace, so `"\\u200b".isspace()` is False and an instruction made
    entirely of them passes an emptiness check while rendering a blank `<<<INSTRUCTION>>>`
    body — the "absence is a named state" rule (docs/prompt-template.md §2) defeated by
    characters nobody can see. Format (`Cf`) and control (`Cc`) characters are therefore
    removed before the check.
    """
    if not isinstance(text, str):
        return True
    visible = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cf", "Cc"))
    return not visible.strip()


def _program(source: Any, name: str) -> Program:
    if not isinstance(source, str):
        raise DatasetError(f"{name} is not a string: {type(source).__name__}")
    if not source.strip():
        raise DatasetError(f"empty {name}")
    return parse(source)


def build_example(
    pair: Any,
    *,
    source: str = "synth",
    instruction: dict[str, str] | None = None,
    instruction_source: str = "template",
) -> TrainingExample:
    """Join one kernel-verified pair to an instruction and check both halves.

    Raises `ParseError` / `ReferenceError` when a program in the pair is not one the
    compiler would accept — a target the compiler rejects is a wrong label, not a hard
    example, and a prompt that cannot be read teaches the model to condition on nonsense.
    Raises `InstructionUnavailable` when no rule recognises the edit; that pair belongs to
    the VLM, not to a placeholder sentence.
    """
    if source not in SOURCES:
        raise DatasetError(f"unknown source {source!r}; expected one of {list(SOURCES)}")
    if instruction_source not in INSTRUCTION_SOURCES:
        raise DatasetError(f"unknown instruction source {instruction_source!r}")

    kind = _field(pair, "kind")
    before_text, target_text = _field(pair, "before"), _field(pair, "after")
    before = _program(before_text, "before")
    target = _program(target_text, "target")

    before_registry = ReferenceRegistry()
    for statement in before.statements:
        before_registry.register(statement)
    target_registry = ReferenceRegistry()
    for statement in target.statements:
        target_registry.register(statement)

    facts = diff_programs(before, target, kind=kind if isinstance(kind, str) else None)

    if instruction is None:
        if instruction_source != "template":
            raise InstructionUnavailable(
                f"instruction_source={instruction_source!r} but no instruction backend supplied one"
            )
        texts = render_instructions(facts)
    else:
        # `template` means "derived from the target by instruction-templates/v1 and true by
        # construction". A caller-supplied sentence has not been through a template and may
        # say anything at all — "Delete the body entirely." would be accepted here — so
        # labelling it `template` would let unverified text count as ground truth, which is
        # exactly the mixing `instruction_source` exists to prevent (§8).
        if instruction_source == "template":
            raise DatasetError(
                "instruction_source='template' but the instruction was supplied by the caller, "
                "not rendered by instruction-templates/v1; label it 'vlm' or 'human' so it can "
                "be filtered out of a target metric"
            )
        missing = [level for level in LEVELS if _is_blank(instruction.get(level))]
        if missing:
            raise DatasetError(f"instruction is missing the level(s): {', '.join(missing)}")
        texts = {level: instruction[level] for level in LEVELS}

    before_volume = _positive(_field(pair, "before_volume"), "before_volume")
    after_volume = _positive(_field(pair, "after_volume"), "after_volume")
    overlap = _field(pair, "iou")
    if not isinstance(overlap, (int, float)) or isinstance(overlap, bool):
        raise DatasetError(f"iou is not a number: {overlap!r}")
    if not (0.0 <= float(overlap) < 1.0):
        raise DatasetError(f"iou {overlap!r} is outside [0, 1): the edit changed nothing measurable")
    # The three numbers are measurements of one pair of solids, so they constrain each other:
    # |A∩B| <= min(|A|,|B|) and |A∪B| >= max(|A|,|B|), hence iou <= min/max, with equality
    # exactly when one solid contains the other. A row that violates it was hand-edited or
    # mis-joined, and `as_verify_instruction` would hand the wrong `expected_volume` straight
    # to `verify/rules.py::check`. The tolerance is for kernel float error, not for slack.
    ratio = min(before_volume, after_volume) / max(before_volume, after_volume)
    if float(overlap) > ratio * (1.0 + 1e-6):
        raise DatasetError(
            f"iou {float(overlap)!r} exceeds min/max volume {ratio!r} "
            f"({before_volume!r} / {after_volume!r}); these cannot be measurements of one pair"
        )

    payload = dict(texts)
    payload["expected_volume"] = after_volume

    record_id = sha256(
        json.dumps(
            _identity(
                source=source,
                kind=facts["kind"],
                before=before_text,
                target=target_text,
                instruction=payload,
                instruction_source=instruction_source,
            ),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    for body, what in ((before_text, "current model"), (target_text, "target program")):
        try:
            refuse_markers(body, what=what)
        except PromptError as exc:
            raise DatasetError(f"record {record_id[:8]}: {exc}") from exc

    record = TrainingExample(
        id=record_id,
        source=source,
        kind=facts["kind"],
        before=before_text,
        target=target_text,
        target_mode=TARGET_MODE,
        edit_facts=facts,
        instruction=payload,
        instruction_source=instruction_source,
        before_volume=before_volume,
        after_volume=after_volume,
        iou=float(overlap),
        valid_refs=before_registry.valid_refs(),
        example_ids=[],
        split="train",
        before_hash=content_hash(before_text),
        template_version=TEMPLATE_VERSION,
        prompt_chars=0,
    )
    record = replace(record, split=split_of(record))
    return replace(record, prompt_chars=measure_prompt(record))


def check_example(record: TrainingExample) -> None:
    """Re-check a record end to end: shape, the headline invariant, then identity.

    The last part is what makes the first two mean anything on a file this process did not
    write. `id`, `before_hash` and `split` are all *derived* values (§8), so checking that
    they are well-formed checks nothing: swap `before` for another program and leave the
    stored hash alone and every shape check still passes, while `render_prompt` renders the
    swapped program under an id that names the original. So they are recomputed from the
    record's own bytes and compared, and the record must equal its own derivation.
    """
    if not isinstance(record, TrainingExample):
        raise DatasetError(f"not a TrainingExample: {type(record).__name__}")
    if record.template_version != TEMPLATE_VERSION:
        raise DatasetError(
            f"record {record.id[:8]} was built for prompt template "
            f"{record.template_version!r}, but this code renders {TEMPLATE_VERSION!r}"
        )
    if record.target_mode != TARGET_MODE:
        raise DatasetError(f"record {record.id[:8]}: unknown target mode {record.target_mode!r}")
    if record.source not in SOURCES:
        raise DatasetError(f"record {record.id[:8]}: unknown source {record.source!r}")
    if record.instruction_source not in INSTRUCTION_SOURCES:
        raise DatasetError(
            f"record {record.id[:8]}: instruction_source {record.instruction_source!r} is "
            "not one of template/vlm/human, so it cannot be filtered out of a target metric"
        )
    for level in LEVELS:
        text = record.instruction.get(level)
        if not isinstance(text, str) or _is_blank(text):
            raise DatasetError(f"record {record.id[:8]}: level {level!r} is empty")
    if record.split not in SPLITS:
        raise DatasetError(f"record {record.id[:8]}: unknown split {record.split!r}")

    target = _program(record.target, "target")
    registry = ReferenceRegistry()
    for statement in target.statements:
        registry.register(statement)
    if [st.op for st in target.statements] != record.edit_facts.get("target_ops"):
        raise DatasetError(f"record {record.id[:8]}: stored target_ops disagree with the program")
    if registry.valid_refs() != record.edit_facts.get("target_refs"):
        raise DatasetError(f"record {record.id[:8]}: stored target_refs disagree with the registry")
    _program(record.before, "before")

    # --- the derived fields, recomputed rather than trusted -------------------------
    recomputed_hash = content_hash(record.before)
    if record.before_hash != recomputed_hash:
        raise DatasetError(
            f"record {record.id[:8]}: stored before_hash {record.before_hash[:16]} is not the "
            f"hash of the stored before-program ({recomputed_hash[:16]}); the prompt half and "
            "the identity of this record disagree"
        )
    recomputed_id = sha256(canonical_json(record).encode("utf-8")).hexdigest()
    if record.id != recomputed_id:
        raise DatasetError(
            f"record {record.id[:8]}: id is not the hash of its own content "
            f"({recomputed_id[:8]}); some field of the identity projection was changed after "
            "the record was built"
        )
    derived_split = split_of(record)
    if record.split != derived_split:
        raise DatasetError(
            f"record {record.id[:8]}: stored split {record.split!r} disagrees with the derived "
            f"split {derived_split!r}; a held-out prompt stored as train is training-set leakage"
        )


# --- rendering ---------------------------------------------------------------------


def _pool_block(example: TrainingExample, level: str, strategy: ContextStrategy) -> str:
    return render_example_block(
        {"text": example.instruction[level], "level": level},
        strategy.build([], example.before),
        example.target,
        strategy_name=strategy.name,
        valid_refs=example.valid_refs,
    )


def render_prompt(
    record: TrainingExample,
    *,
    level: str = DEFAULT_LEVEL,
    pool: Mapping[str, TrainingExample] | None = None,
    strategy: ContextStrategy | None = None,
    history: Sequence[str] | None = None,
) -> str:
    """The prompt half, rendered by `editor/prompt.py` — the same renderer inference uses."""
    if level not in LEVELS:
        raise DatasetError(f"unknown level {level!r}; expected one of {list(LEVELS)}")
    strategy = strategy or CurrentOnly()
    blocks = []
    for example_id in record.example_ids:
        if pool is None or example_id not in pool:
            raise DatasetError(
                f"record {record.id[:8]} cites few-shot example {example_id[:8]}, which is not "
                "in the supplied pool; a prompt cannot be rendered from an unresolvable citation"
            )
        blocks.append(_pool_block(pool[example_id], level, strategy))
    return render_edit_prompt(
        {"text": record.instruction[level], "level": level},
        strategy.build(list(history or []), record.before),
        strategy_name=strategy.name,
        examples=blocks,
        valid_refs=record.valid_refs,
    )


def render_example(
    record: TrainingExample,
    *,
    level: str = DEFAULT_LEVEL,
    pool: Mapping[str, TrainingExample] | None = None,
    budget: int | None = None,
) -> str:
    """Prompt + supervised completion: exactly the byte sequence the trainer sees."""
    rendered = render_prompt(record, level=level, pool=pool) + training_target(record.target)
    cost = surrogate_chars(rendered)
    if budget is not None and cost > budget:
        extra = (
            f" ({len(rendered)} actual, non-ASCII counted at {CHARS_PER_TOKEN}x)"
            if cost != len(rendered)
            else ""
        )
        raise ContextOverflow(
            f"record {record.id[:8]}: rendered example is {cost} chars{extra} > {budget} budgeted"
        )
    return rendered


def measure_prompt(record: TrainingExample, pool: Mapping[str, TrainingExample] | None = None) -> int:
    """The longest of the three levels' prompts.

    The record carries all three instructions, so a single number can only honestly be the
    worst case; quoting the default level's length would understate two thirds of the file.
    """
    return max(len(render_prompt(record, level=level, pool=pool)) for level in LEVELS)


def surrogate_chars(text: str) -> int:
    """The length of `text` in budget units, which is not always `len(text)`.

    `CHARS_PER_TOKEN = 3` is an ASCII figure. Decision D4 (§6) makes instruction text *data*:
    the JSONL is written with `ensure_ascii=False` and a Korean or Chinese instruction
    round-trips unchanged, and for those scripts a subword tokenizer emits roughly one token
    per character, not one per three. A record of 1134 Hangul characters plus 1936 ASCII ones
    fits a 3072-char budget while costing about 1492 tokens against a declared `max_ctx` of
    1024 — the surrogate erring in the unsafe direction on exactly the case §6 says is
    supported. Counting a non-ASCII character as `CHARS_PER_TOKEN` budget units makes it err
    the safe way instead. It is still a surrogate: TODO(M3) re-validate against the real
    `model.base` tokenizer on the GPU host before any claim about true context fit.
    """
    return len(text) + (CHARS_PER_TOKEN - 1) * sum(1 for ch in text if ord(ch) > 0x7F)


def budget_chars(cfg: Mapping[str, Any]) -> int:
    """The declared surrogate budget, read from `config/default.yaml`'s `model.max_ctx`."""
    max_ctx = cfg.get("model", {}).get("max_ctx")
    if not isinstance(max_ctx, int):
        raise DatasetError("config has no integer model.max_ctx, so no budget can be declared")
    return max_ctx * CHARS_PER_TOKEN


def as_verify_instruction(record: TrainingExample, level: str) -> dict[str, Any]:
    """The dict `verify/rules.py::check` and `verify/repair.py::_visual` read.

    Expectations are withheld from a level that stated no number: failing a model on a
    dimension its instruction never gave would make the functional tier structurally
    unpassable and inflate stage-2 failures against G4.
    """
    if level not in LEVELS:
        raise DatasetError(f"unknown level {level!r}")
    text = record.instruction[level]
    out: dict[str, Any] = {"text": text, "level": level}
    if pins_dimensions(text, record.edit_facts):
        for key in ("expected_volume", "expected_bbox"):
            if key in record.instruction:
                out[key] = record.instruction[key]
    return out


def iter_prompt_target(
    records: Iterable[TrainingExample],
    level: str = DEFAULT_LEVEL,
    pool: Mapping[str, TrainingExample] | None = None,
) -> Iterator[tuple[str, str]]:
    """(prompt, supervised completion) — all `scripts/train.py` needs, and torch-free."""
    for record in records:
        yield render_prompt(record, level=level, pool=pool), training_target(record.target)


# --- datasets ----------------------------------------------------------------------


def attach_examples(
    records: Sequence[TrainingExample], *, shots: int = 1, seed: int = 0
) -> list[TrainingExample]:
    """Cite `shots` few-shot neighbours per record, drawn only from the train split.

    Three exclusions, each closing a different way the prompt half could contain the answer:

    - **held-out records**, which would leak the evaluation set into a training prompt;
    - **the same `before`**, which would show the model the answer to its own question;
    - **the same target**, which shows it the answer to a *differently phrased* question.
      The third is not hypothetical and is not covered by the second: `hole_pattern_change`
      draws `(2, 4)` and `(3, 4)`, so two records with different before-programs — different
      `before_hash`, so both survive the second filter — reach the identical after-program.
      Cite one from the other and the exemplar's `<<<EDIT>>>` block is byte-for-byte the
      target the model is being asked to produce.
    """
    if shots < 0:
        raise DatasetError(f"shots must not be negative: {shots}")
    candidates = [r for r in records if split_of(r) == "train"]
    pool = {r.id: r for r in records}
    # Hashed, not compared as text: whitespace is not an edit (`content_hash`), so two
    # cosmetically different spellings of one program must count as the same answer.
    target_hash = {r.id: content_hash(r.target) for r in records}
    out: list[TrainingExample] = []
    for record in records:
        rng = random.Random(f"{seed}:{record.id}")
        eligible = [
            r
            for r in candidates
            if r.id != record.id
            and r.before_hash != record.before_hash
            and target_hash[r.id] != target_hash[record.id]
        ]
        eligible.sort(key=lambda r: r.id)
        chosen = rng.sample(eligible, min(shots, len(eligible))) if eligible else []
        cited = replace(record, example_ids=[r.id for r in chosen])
        out.append(replace(cited, prompt_chars=measure_prompt(cited, pool)))
    return out


def build_dataset(
    pairs: Iterable[Any],
    *,
    source: str = "synth",
    shots: int = 0,
    seed: int = 0,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[list[TrainingExample], list[Refusal]]:
    """Build every record that can be built, and say why each of the rest could not.

    Only the three declared rejection classes are caught — a parse failure, a dangling
    reference, and an edit no rule recognises. Anything else is a bug in the builder, and
    swallowing it here would report a shortfall instead of a traceback (the argument
    `data/synth/synthesize.py::_build` already makes about generators).
    """
    built: list[TrainingExample] = []
    refused: list[Refusal] = []
    for pair in pairs:
        try:
            built.append(build_example(pair, source=source))
        except (ParseError, ReferenceError, InstructionUnavailable) as exc:
            kind = "unknown"
            with contextlib.suppress(DatasetError):
                kind = str(_field(pair, "kind"))
            refused.append(Refusal(kind=kind, reason=f"{type(exc).__name__}: {exc}"))
    if shots:
        built = attach_examples(built, shots=shots, seed=seed)
    if cfg is not None:
        budget = budget_chars(cfg)
        pool = {r.id: r for r in built}
        for record in built:
            for level in LEVELS:
                render_example(record, level=level, pool=pool, budget=budget)
    return built, refused


# --- jsonl -------------------------------------------------------------------------


def write_examples(records: Iterable[TrainingExample], path: str | Path) -> int:
    """Write one JSON object per line, deduped by id. Returns the number of lines written.

    Duplicated rows silently reweight the training set, so the second occurrence of an id is
    dropped rather than appended.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    written = 0
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            check_example(record)
            if record.id in seen:
                continue
            seen.add(record.id)
            row = asdict(record)
            handle.write(json.dumps({key: row[key] for key in FIELDS}, ensure_ascii=False) + "\n")
            written += 1
    return written


def example_from_row(row: Mapping[str, Any]) -> TrainingExample:
    missing = [name for name in FIELDS if name not in row]
    if missing:
        raise DatasetError(f"missing field {missing[0]!r}")
    if row["template_version"] != TEMPLATE_VERSION:
        raise DatasetError(
            f"unknown prompt template version {row['template_version']!r}; this code renders "
            f"{TEMPLATE_VERSION!r} and will not adapt a record built for another one"
        )
    record = TrainingExample(**{name: row[name] for name in FIELDS})
    check_example(record)
    return record


def read_examples(path: str | Path) -> Iterator[TrainingExample]:
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"line {number} is not JSON: {exc}") from exc
            yield example_from_row(row)


def build_from_pairs(pairs_path: str | Path, out_dir: str | Path, *, shots: int = 0) -> tuple[int, int]:
    """`pairs.jsonl` -> `examples.jsonl` + `pending_vlm.jsonl`. Returns (written, refused)."""
    rows = [
        json.loads(line) for line in Path(pairs_path).read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    built, refused = build_dataset(rows, shots=shots)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written = write_examples(built, directory / "examples.jsonl")
    with (directory / "pending_vlm.jsonl").open("w", encoding="utf-8") as handle:
        for item in refused:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    return written, len(refused)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Join kernel-verified pairs to instructions and prompts.")
    ap.add_argument("--pairs", default="data/synth/out/pairs.jsonl")
    ap.add_argument("--out", default="data/synth/out")
    ap.add_argument("--shots", type=int, default=0, help="few-shot blocks per prompt")
    args = ap.parse_args()
    written, pending = build_from_pairs(args.pairs, args.out, shots=args.shots)
    print(
        f"wrote {written} training examples -> {args.out}/examples.jsonl; "
        f"{pending} pairs need a VLM -> {args.out}/pending_vlm.jsonl"
    )


if __name__ == "__main__":
    main()
