# Prompt Template & Training-Record Spec — DSL v1

**Status:** decided, M3. Implemented by `editor/prompt.py` (the envelope),
`data/synth/instructions.py` (the three levels) and `data/synth/examples.py` (the record).

`dsl/grammar.md` is **frozen** and says nothing about prompts. The envelope is a decision
*around* DSL v1, not a change to it — nothing here adds a DSL keyword — so it is written down
here instead, and module docstrings cite this file the way they cite `grammar.md §6`.

Four decisions had to be made before any of this was testable, because a test cannot pin an
unstated choice. They are D1–D4 below.

---

## 1. Delimiters (decision **D2**)

The authority is not prose but `dsl/parser.py::_TOKEN_RE` plus the comment strip
`code = raw.split("#", 1)[0]`. Every character a *valid* DSL program can contain is already a
token:

| Char | Token | Usable as a section delimiter? |
|---|---|---|
| `=` | `EQUALS` | No — every `feature_def` and every `key=value` arg (§3). |
| `(` `)` | `LPAREN`/`RPAREN` | No — every operation call. |
| `[` `]` | `LBRACKET`/`RBRACKET` | No — lists and `pat1[*]` (§5). |
| `;` `.` `,` `*` | `SEMI`/`DOT`/`COMMA`/`STAR` | No — all structural. |
| `#` | comment to EOL | **No, and this is the trap.** A DSL line may legally *begin* with `#`; grammar §3 and §7 both show it. Markdown headers (`# TASK`) collide with legal DSL. The obvious default is the wrong one. |
| `"` | `STRING` | No — `value ::= string` (§3). |
| letters/digits/`_` | `IDENT`/`NUMBER` | No — a bare-word banner is a valid IDENT. |
| space/tab/newline | `SKIP` | No — §1.4 makes the DSL whitespace-insensitive, so a blank line cannot delimit either. |

Everything else hits `(?P<MISMATCH> .)` → `ParseError`. That is the property exploited.

**Chosen alphabet: `<` and `>`.** A marker is `<<<NAME>>>`, alone on a line, at column 0.

1. `<` is a MISMATCH character, so a parseable DSL line cannot contain one outside two escapes.
2. Escape A, a comment: `#` must come first, so the line does not begin with `<`.
3. Escape B, a string literal: `"` must come first *on the same line* (the tokenizer runs per
   line, so `STRING` cannot span a newline), so the line does not begin with `<`.
4. Therefore **no line of a parseable DSL program begins with `<` at column 0**, and a
   whole-line, column-0 marker cannot collide with DSL content.
5. The TASK block forbids comments in the output, which closes escape A at the source and is
   what makes `<<<END>>>` unspoofable in a well-formed completion rather than merely unlikely.

Rejected: backticks are lexically safe but models emit ``` spontaneously, so a fence says
nothing about *who* wrote it and nests badly with few-shot blocks. `---` is safe only by
accident (`-3` is a NUMBER, a bare `-` is MISMATCH), too close to number syntax to state as a
rule.

**Collision policy: refuse, do not escape.** `editor.prompt.refuse_markers` rejects any body
containing `<<<`, and `data.synth.examples.build_example` re-raises that as a `DatasetError`
naming the record. The two reachable vectors are both covered by one rule: a `<<<END>>>` in a
comment is invisible to the parser but visible to a naive splitter, and a `<<<EDIT>>>` inside
a `STRING` argument is visible to both. Escaping was rejected because it would make the model
transform its own program to fit the envelope, and a model that never escapes never
mis-escapes (§7).

## 2. Marker grammar

```
marker  ::= "<<<" NAME (" " attr)* ">>>" "\n"     # column 0, whole line
NAME    ::= [A-Z][A-Z0-9_]*
attr    ::= key "=" value
key     ::= [a-z][a-z0-9_]*
value   ::= [A-Za-z0-9_.]+
```

`=` inside a marker is harmless: the collision analysis is per *line*, and the line already
began with `<`.

**Closed NAME set — twelve names, the whole vocabulary:** `TASK`, `OPS`, `EXAMPLES`,
`EXAMPLE`, `INSTRUCTION`, `CONTEXT`, `REFS`, `EDIT`, `REJECTED`, `FEEDBACK`, `END`, `NONE`.
A thirteenth is a spec change with a version bump.

Rendering rules, all mandatory and all tested:

- LF endings, UTF-8, no trailing whitespace on any line.
- A section is a marker line, then a body ending in exactly one `\n`.
- **Every section is always present, always in the same order.** An empty body renders the
  single line `<<<NONE>>>`. Absence is a named state, never a missing section.
- Bodies containing DSL are inserted **verbatim, byte for byte** — never reformatted. A
  reformat would silently change a training target's bytes relative to `pairs.jsonl`'s
  `after`, a mismatch invisible to any test that compares programs semantically.
- Rendering is a pure function of its inputs.

## 3. Edit prompt (decision **D1**: the target is the whole edited program)

Section order: `TASK`, `OPS`, `EXAMPLES`, `INSTRUCTION`, `CONTEXT`, `REFS`, `EDIT`. Fixed and
cacheable first, retrieved-but-shared next, per-call variable last, and the continuation point
last of all, so the model's first generated token is the first character of the program.

TASK body, `kind=edit` — constant text, byte-identical in every edit prompt:

```
You are editing a CAD part written in DSL v1.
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
  itself with replace(...), which re-binds downstream references.
```

The last rule encodes grammar §8's `edit` vs `replace` boundary, the most confusable decision
in the DSL and the one RQ1 depends on. "No comments" is load-bearing for §5's extraction, not
stylistic.

**D1 — whole program, not a diff.** Forced by existing code: `verify/repair.py::run` compiles
the model's own output directly via `_compile(dsl_text)`. Anything else would need an
unspecified splice step, and a splice is exactly where grammar §6 re-binding breaks. It also
makes the training target literally `EditPair.after`, so "the target parses and resolves" is
checkable with no transformation in between.

**OPS card — derived, never hand-copied.** CLAUDE.md makes `dsl/registry.py`'s closed sets a
sync invariant with grammar §5; a hand-written card would be a third copy free to drift from a
frozen spec. `editor.prompt.ops_card()` generates it from `dsl.registry.OP_ROLES` and
`dsl.ast.NEW_OP_REQUIRED_ARGS`. `requires=` means exactly "the args `validate_new_op` rejects
the statement without", so `requires=none` on a base op is true rather than a lie by omission;
grammar §4's fuller "key args" column is deliberately *not* copied in, because the arg
vocabulary is learned from data and from `<<<EXAMPLES>>>`.

One module constant, `editor.prompt._GRAMMAR_SUPPLEMENT_*`, covers what the closed sets do not
describe: `edit`'s required args (`target`, `set`, `value`, grammar §4.1) and
`roles=inherited` for `replace`/`pattern`/`mirror` (grammar §5's "inherits" / "each instance
carries" rows). It is guarded by a test that reads the frozen grammar — the op *names* from
§4's row headers **and** `edit`'s own "Key args" cell — so neither the set nor its one
hand-written entry can go stale unnoticed. `roles=inherited` is §5 prose rather than a table
cell, so what is asserted for those three is that they appear in no role set.

**A known gap, recorded rather than papered over.** `dsl/ast.py::NEW_OP_REQUIRED_ARGS` has no
`edit` entry, so `edit(target=b);` parses *and* resolves although §4.1 lists `set` and `value`.
The card states the grammar's requirement, which is the stricter and correct thing to teach a
model; closing the enforcement gap belongs in `dsl/`, which CLAUDE.md freezes. A test pins both
halves of that sentence so the divergence stays visible.

**EXAMPLES.** Each block is the live sequence plus its completion — the task, written twice:
`<<<EXAMPLE>>>`, `<<<INSTRUCTION>>>`, `<<<CONTEXT>>>`, `<<<REFS>>>`, `<<<EDIT>>>`, completion,
`<<<END>>>`. The section is unambiguous although it reuses the outer names: `<<<EXAMPLE>>>` is
the only opener and a block runs to and including its `<<<END>>>`. No `EXAMPLES_END` marker is
needed and none is added.

**INSTRUCTION.** Body is `instruction["text"]`; empty text raises `PromptError`, never an
empty section. `level` ∈ {`parameter`, `operation`, `functional`} renders as
`level=unspecified` when absent, so the marker line's shape is constant.

`expected_volume` / `expected_bbox` are **deliberately not rendered**. They are
`verify/rules.py`'s inputs; a target volume in the prompt would let a model satisfy the rule
stage by emitting geometry of the right size without performing the instructed edit — it would
corrupt the check that stage exists to make.

**REFS.** `valid_refs`, one per line, sorted, verbatim. `None` ("not computed") and `[]`
("computed, empty") both render `<<<NONE>>>` because to the model they are the same
instruction, per the TASK rule above; the distinction is preserved in the record.

## 4. Repair prompt

Section order: `TASK`, `OPS`, `INSTRUCTION`, `REJECTED`, `FEEDBACK`, `EDIT`.

TASK body, `kind=repair` — constant text:

```
You are repairing a CAD part written in DSL v1.
The program in <<<REJECTED>>> was produced for the change in <<<INSTRUCTION>>> and was
rejected by the verification loop for the reasons in <<<FEEDBACK>>>.
Write a corrected complete program after <<<EDIT>>>, then a line containing only <<<END>>>.
Rules:
- Output DSL v1 only: no prose, no comments, no code fences.
- Output the whole program, not a diff.
- Use only the operations in <<<OPS>>>.
- Fix every reason in <<<FEEDBACK>>>. Change nothing else.
```

`kind=edit` vs `kind=repair` on the first line makes the two kinds distinguishable from the
first token, by a reader, a test, and a record loader.

FEEDBACK is `verify/repair.py::feedback(...)`'s string inserted verbatim, its own header
included. That function already owns the reader-facing formatting, and its stage names
(`kernel:`, `rules:`) are what tell the model which part of its program to change; re-wording
here would create two sources of truth for what a rejection looks like.

Three omissions, each argued rather than defaulted:

- **No EXAMPLES** — as `build_repair_prompt`'s docstring already states; retrieval keyed on the
  instruction returns what the failed attempt already saw, and a successful *edit* does not
  demonstrate recovery from a named stage failure.
- **No CONTEXT** — the rejected program *is* the context and is quoted verbatim; running a
  summarizing strategy over it could remove the statement that must change.
- **No REFS** — `EditBackend.repair(dsl, instruction, feedback)` has no channel to supply them,
  and refs synthesized from a program the kernel refused may be meaningless. When the failure
  *is* a reference failure, the feedback already names the offending reference.

`RepairOutcome.failure_log` accumulates every round but `run` passes only the latest message.
The template renders exactly what it is given — one FEEDBACK body. If M6 wants the history it
concatenates into that body; it does not add a section.

## 5. Completion delimitation and extraction

- The prompt ends with exactly `<<<EDIT>>>\n` and nothing after it.
- The completion is the program, then a line containing only `<<<END>>>`.
- The training target is `after.rstrip("\n") + "\n<<<END>>>\n"`: the stop marker is *trained*,
  not merely enforced at decode time.
- `editor.prompt.stop_sequences()` gives the decoder `<<<END>>>` plus a defensive `\n<<<`.

`extract_completion` is the point of the whole design. **A truncated DSL program still
parses** — dropping the last statement of a grammar §7 chain yields a program the kernel
builds, just not the edit that was asked for. Without a mandatory terminator, truncation is
indistinguishable from a smaller edit and would be scored as a *wrong edit* rather than an
incomplete generation. The marker turns that into a named failure.

Steps: take the span after the last `<<<EDIT>>>` line if there is one (so a decode that echoes
its prompt is handled like one that does not); find the first line equal to `<<<END>>>` or
raise; strip surrounding blank lines; refuse if any remaining line starts with `<<<`; refuse if
empty. Tolerance is exactly one thing — surrounding blank lines. No fence stripping, no prose
skipping, no "longest code-looking span": tolerant extraction hides a train/infer mismatch
instead of reporting it.

**"Line" means `str.splitlines`, the same call `dsl/parser.py::_tokenize` makes.** This is not
a detail: `text.split("\n")` agrees with the parser on LF and disagrees on every other
terminator a decoder can emit, and it misattributes in *both* directions.

| Decode | `split("\n")` | `splitlines()` |
|---|---|---|
| CRLF | last line is `<<<END>>>\r`, never equal to `<<<END>>>` → "may have been truncated" about a whole program | terminated, extracted, parses |
| U+2028 / U+0085 | the marker is *inside* a line, so the envelope's own text is handed to `parse` → `ParseError`, i.e. charged to **parse-rate** | terminated, extracted, parses |

Both are a well-formed program reported as a failure of something else, which is the single
thing this section exists to prevent. Aligning on the parser's own line rule removes the
disagreement rather than adding a second tolerance.

`PromptError` is deliberately **not** `ParseError`. CLAUDE.md records that exception class
names are load-bearing and `ParseError` counts against parse-rate; an envelope failure is a
decoding problem, and charging it to parse-rate would misattribute it.

**Who calls it: the backend.** `EditBackend.generate` and `.repair` return DSL with the
envelope already removed, because only the backend sees the raw decode where truncation is
detectable, and `verify/repair.py` takes `repair(...)`'s value straight into `_compile` with
nowhere to put an extraction step. Test doubles returning bare DSL stay valid and must not be
passed through the extractor.

## 6. The three instruction levels (decision **D4**: English)

`instruction-templates/v1`, in `data/synth/instructions.py`. The level names are exactly
`parameter` / `operation` / `functional` — the same three keys as `config/default.yaml`'s
`operating.tiers`, so tier routing is a dict lookup rather than a mapping table that can drift.

**Facts before sentences.** The numbers are extracted by diffing the two parsed ASTs, not by
widening `EditPair` to carry what the generator chose. Three reasons: it works for a *real*
before/after pair where no generator state exists; the sentence is then derived from the very
program the model must emit, so text and target cannot disagree; and it changes nothing in
`synthesize.py`, so `pairs.jsonl` keeps exactly its six keys. References are resolved through
the program (`h1.on = body.face_top → body → extrude.profile = sk → sketch.rect.w`), never by
position — `hole_pattern_change` contains two rect sketches, so "the first rect" would pick the
throwaway marker instead of the plate.

**Functional does not mean invented.** "Functional" is *the outcome stated without numbers*,
not a purpose. "Make the shaft square so it can be gripped by a wrench" is a fabrication: the
generator does not know why. That wording is refused; the outcome wording is used.

**A clause that calls something *unchanged* is read out of both programs.** Every template has
at least one — "leaving the 40 mm by 40 mm by 10 mm body unchanged", "the 5 mm radius, 5 mm
deep hole and the … plate stay as they are", "without changing how far it extends". Reading
that value from the before-program alone makes the clause an *assumption*, and an assumption
here produces the worst output this module can make: a fluent sentence quoting a real fact that
is no longer true of the target. The fabrication guard cannot see it — the number *is* in the
facts, it has merely stopped describing the after-program. So `_same_in_both` reads the value
from both ASTs and a disagreement is `InstructionUnavailable`. A pair that changed the profile
*and* the length, or the pattern *and* the plate, is a compound edit no template covers, which
is the VLM's case by definition.

**Fabrication guard.** Every numeral a rendered sentence states must be the `_fmt` of a value
the diff actually found, or `FabricatedNumber` is raised at render time. Backtick-quoted spans
are stripped before the scan: they hold identifiers and rendered code (`h1`, `sk2`,
`chamfer(on=body.edge_top, dist=3)`), which are names, not dimensions.

**A numeral is a whole token.** `\d+` alone reads `2` out of "a 2nd flat" and `2` out of `sk2`,
and that is wrong in opposite directions for the guard's two consumers at once:
`pins_dimensions` would report a dimension the sentence never gave and hand
`verify/rules.py::check` an `expected_volume` for it, while `check_no_fabricated_numbers` would
either bless the ordinal as the known fact `2` or reject the sentence as fabricated, depending
only on which numbers the diff happened to find. The scan therefore refuses a digit run
preceded by an identifier character or a `.`, and refuses an English ordinal suffix. A unit
suffix is deliberately *not* excluded — `999mm` must still be caught as a fabrication.

**`pins_dimensions` is computed, not declared**: a level pins dimensions iff its rendered text
states at least one numeral drawn from the facts. Today that is `true, true, false` for every
kind; computing it keeps the flag correct if a template is re-worded.
`as_verify_instruction(record, level)` therefore withholds `expected_volume` from a level that
stated no number — failing a model on a dimension its instruction never gave would make the
functional tier structurally unpassable and inflate stage-2 failures against G4.

**D4 — language.** Templated instructions are English, matching CLAUDE.md's code/docstring
convention. Instruction text is nevertheless *data*, so the JSONL is written with
`ensure_ascii=False` and round-trips non-ASCII unchanged; a bilingual or VLM-authored
instruction is therefore representable, and must carry `instruction_source` other than
`"template"` so it can be filtered out of any target metric.

**When no rule recognises the edit** the answer is `InstructionUnavailable`, never a
placeholder sentence. That is exactly the case `data/instruct/generate.py`'s VLM covers, and
`build_dataset` returns those pairs as `Refusal`s so the absence stays visible and countable.

## 7. Why this respects grammar §1.4

§1.4: *"few keywords, regular structure, whitespace-insensitive — lowers the model's syntax
error rate."*

- **Few keywords.** Twelve marker names, closed. The DSL gains **zero** keywords; grammar.md is
  untouched. The `<<< >>>` frame makes the vocabulary disjoint from the DSL's identifier space
  by construction, so no marker name can shadow a feature name.
- **Regular structure.** One shape everywhere: marker line, body, next marker. Sections always
  in the same order; an empty body is `<<<NONE>>>` rather than a missing section, so the model
  never infers structure from what is absent. Exactly one section (EXAMPLES) nests, one level
  deep, and its content is a repetition of the live sequence — not a second notation.
- **Whitespace-insensitive.** Only marker lines are position-sensitive, in exactly one way
  (column 0, whole line, exact match). Programs are inserted verbatim.
- **Lowers syntax error rate.** The strongest claim available: **no character of DSL v1
  requires escaping inside any section.** `= ( ) [ ] ; . , * " #` all pass through literally,
  because the marker alphabet is disjoint from the lexicon. Add one trained stop marker, one
  output format, and one renderer shared by training and inference, so the model never meets a
  prompt shape at inference it did not see in training.

## 8. The training record (`train-example/v1`)

`data.synth.examples.TrainingExample`, one JSON object per line in `examples.jsonl`. An
`EditPair` is evidence that a *program builds*; a `TrainingExample` is evidence that a
*specific sentence maps to that program*.

| Field | Why it exists |
|---|---|
| `id` | sha256 of `canonical_json(record)`, the identity projection: source, kind, the two **content hashes**, the three instruction texts, `instruction_source`, and both template versions. Excludes `split`, `example_ids` and `prompt_chars`, which are assigned after identity is fixed. |
| `source` | `synth` \| `real`. CLAUDE.md: synthetic data does not count toward any target metric. Without this on every row that rule is unenforceable where it matters. |
| `kind` | Stratified split and per-kind metrics; also selects the template table. |
| `before` / `target` | The prompt's context and the supervised program. |
| `target_mode` | `full_program` (D1), stated so a future incremental mode cannot coexist unnamed in one file. |
| `edit_facts` | The AST diff: `kind`, `target_ops`, `target_names`, `new_names`, `target_refs`, plus the kind-specific numbers. What makes each sentence checkable. |
| `instruction` | The three levels plus `expected_volume` — the exact key `verify/rules.py::check` reads, stored under the consumer's own name so the adapter is a filter, not a translation. |
| `instruction_source` | `template` \| `vlm` \| `human`. A templated sentence is derived from the target and true by construction; a VLM one is a guess. Mixing them unlabelled would let unverified text count as ground truth. |
| `before_volume` / `after_volume` / `iou` | Kernel evidence carried over from `EditPair`. |
| `valid_refs` | `ReferenceRegistry.valid_refs()` over `before` — precisely the list `edit_once` hands `EditBackend.generate(..., valid_refs=)` for constrained decoding (RQ2), precomputed so training and inference feed the model the same list. |
| `example_ids` | Few-shot provenance, drawn only from the train split so the evaluation set cannot leak into a prompt. |
| `split` | Stored for readability but **derived** by `split_of`, which reads the id and the source; a stored value can never quietly disagree. |
| `before_hash` | Content hash of the prompt half, so leakage can be checked in both directions. |
| `template_version` | The record was built for one prompt shape; `check_example` refuses a record built for another rather than adapting it. |
| `prompt_chars` | The **longest** of the three levels' rendered prompts. The record carries all three instructions, so one number can only honestly be the worst case. |

**Content hashing is over the parsed AST, not the text.**
`tests/test_synthesis_and_metrics.py` already establishes that whitespace is not an edit, so
`PLATE` and `PLATE.replace(";\n", ";\n\n")` must collide while a changed dimension must not.

**Splits.** `split_of_id` buckets on the first byte of the id (`< 0x1a` ≈ 10% held out), so the
split is a function of the data rather than of generation order. `split_of` applies it to
`before_hash` — the *prompt* half — so two records that share a `before` can never land on
opposite sides, which is the leakage a whole-record key would allow. A synthetic record can
never be assigned `heldout_real`: `assign_split` refuses it, because every target metric is
measured on real parts only.

**Derived means recomputed, not merely stored.** `id`, `before_hash` and `split` are all
functions of other fields, so checking that they are *well-formed* checks nothing: swap
`before` for another program, leave the stored hash alone, and every shape check still passes
while `render_prompt` renders the swapped program under an id that names the original.
`check_example` therefore recomputes all three from the record's own bytes and refuses a
disagreement, and `assign_split` refuses to *write* a split other than the derived one — a
caller who could move a held-out record into `train` would move an evaluation prompt into the
training set with nothing reporting it. A non-hex id is a `DatasetError` like every other
malformed-record fault, never the bare `ValueError` `int(..., 16)` raises: CLAUDE.md makes
exception class names load-bearing, and a loose `ValueError` here is indistinguishable from
`dsl.registry.ReferenceError`, which is counted against a different layer.

**Three exclusions on `example_ids`, not two.** A few-shot neighbour must not be held out
(that leaks the evaluation set), must not share this record's `before` (that shows the model
the answer to its own question), **and must not share its target** (that shows it the answer to
a differently-phrased question). The third is not hypothetical: `_hole_pattern_change` draws
`(2, 4)` and `(3, 4)`, so two pairs with different before-programs — different `before_hash`,
so both survive the second rule — reach the identical after-program. Going from 2 holes to 4
and from 3 holes to 4 are different questions with one answer, and citing either for the other
puts the target verbatim in the prompt.

**The kernel evidence has to be self-consistent.** `before_volume`, `after_volume` and `iou`
are three measurements of one pair of solids, so they constrain each other:
|A∩B| ≤ min(|A|,|B|) and |A∪B| ≥ max(|A|,|B|), hence `iou ≤ min/max`, with equality exactly
when one solid contains the other (the cylinder-in-prism case, which is why the comparison
carries a float tolerance rather than being strict). A row violating it was hand-edited or
mis-joined, and `as_verify_instruction` would hand the wrong `expected_volume` straight to
`verify/rules.py::check`, grading every later model against fiction.

**`instruction_source="template"` is a claim, so it is checked.** `template` means "rendered by
instruction-templates/v1 from the target, and true by construction". A sentence the caller
supplied has not been through a template and may say anything at all — `build_example` refuses
to label it `template`, so unverified text cannot enter a file as ground truth. Emptiness is
judged after Unicode format and control characters are removed: `"\u200b".isspace()` is False,
so a `.strip()` check alone accepts an instruction made of zero-width spaces, which renders a
blank `<<<INSTRUCTION>>>` body and defeats §2's "absence is a named state".

**Refusals are counted, not dropped.** `build_dataset` returns `(built, refused)` and catches
exactly three classes — `ParseError`, `ReferenceError`, `InstructionUnavailable`. Anything else
is a builder bug and must surface as a traceback, the argument `synthesize.py::_build` already
makes about generators.

## 9. Length budget (decision **D3**) and what is *not* proven here

`budget_chars(cfg) = cfg["model"]["max_ctx"] * CHARS_PER_TOKEN`, with `CHARS_PER_TOKEN = 3` — a
declared character surrogate, because the real tokenizer (`transformers`) is not installed on
this machine. Overflow raises `ContextOverflow` naming the record and both lengths; it is never
a right-trim.

**The surrogate is script-aware, because 3 is an ASCII figure.** Decision D4 makes instruction
text *data* and this section's own round-trip guarantee supports a Korean or Chinese sentence,
but a subword tokenizer emits roughly one token per CJK character, not one per three. Counting
those at one char each let a record of 1134 Hangul plus 1936 ASCII characters pass a 3072-char
budget while costing about 1492 tokens against a declared `max_ctx` of 1024 — the surrogate
erring in the *unsafe* direction on precisely the case §6 says is supported.
`surrogate_chars(text)` therefore charges a non-ASCII character `CHARS_PER_TOKEN` budget units
so the error is conservative instead. It remains a surrogate, and the TODO below still stands:
a real token count needs the real tokenizer. `prompt_chars` is deliberately left as the true
character length — it is a reported statistic about the file, not the budget comparison.

**TODO(M3), unproven here and belonging to the GPU host:**

- **True token length ≤ `model.max_ctx`.** Needs the real tokenizer. What is checked here is
  the surrogate, and the safety factor must be re-validated before any claim about context fit.
- **Loss masking** — that prompt tokens are masked and only completion tokens supervised is a
  collator property with no torch-free assertion. The byte-exact completion span is the
  strongest available proxy and must not be described as verifying masking.
- **Delimiter token-boundary safety** — that `<<<` tokenizes consistently and does not merge
  with adjacent characters is tokenizer-specific.
- **EOS / special-token handling** at the end of the completion, same reason.
- **VLM instructions for unrecognised edits** — no VLM is present; only the absent-state
  behaviour is testable, and a VLM instruction's truthfulness is not checkable by this path at
  all, which is why `instruction_source` exists.
- **Learning outcomes** — that training on these records improves parse rate, ref-break rate or
  auto-confirm rate is not a data invariant.
