"""
Self-repair loop + human handoff.

If any of the four verification stages fails, the failure reason is
structured and fed back to the model, for up to N rounds
(config: verify.repair.max_self_repair); if it still fails, the case is
handed off to the human review queue. Approve/reject labels flow back in
as improvement data (proposal §10, "downstream application").

Extends CADCodeVerify's generate-verify loop for the editing task.

The design decision that matters here is that a stage which cannot run is recorded as
NOT RUN, never as a pass. Two of the four stages need a local VLM and the part classifier
from the prior project stage, and neither exists yet. A loop that silently treated them as
satisfied would report a defect recall for a four-stage loop while running two — G4 would
be measured against something that was never there. `RepairOutcome.stages_run` makes the
difference visible in every result the loop produces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from editor.model import ModelUnavailable, require_backend
from verify import kernel as kernel_stage
from verify import rules as rules_stage
from verify import type_check as type_stage
from verify import visual as visual_stage
from verify.visual import StageUnavailable


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    NOT_RUN = "not_run"


@dataclass
class StageReport:
    name: str
    verdict: Verdict
    detail: str = ""

    @property
    def blocking(self) -> bool:
        """Only an outright failure blocks. A stage that did not run decides nothing."""
        return self.verdict is Verdict.FAIL


@dataclass
class RepairOutcome:
    resolved: bool
    rounds: int
    final_dsl: str
    escalated_to_human: bool = False
    failure_log: list[str] = field(default_factory=list)
    stages_run: list[str] = field(default_factory=list)
    stages_skipped: list[str] = field(default_factory=list)

    @property
    def fully_verified(self) -> bool:
        """True only when all four stages actually ran and passed.

        `resolved` means "nothing we could check objected". They are different claims, and
        conflating them is how a partial loop comes to look like a complete one.
        """
        return self.resolved and not self.stages_skipped


def _run_stages(
    dsl_text: str,
    instruction: dict,
    cfg: dict,
    *,
    before_solid: Any = None,
    judge: Any = None,
    classifier: Any = None,
    renderer: Any = None,
) -> list[StageReport]:
    """Run every stage that has what it needs, in the order the proposal defines."""
    reports: list[StageReport] = []

    kernel_result = kernel_stage.check(dsl_text, cfg)
    reports.append(
        StageReport(
            "kernel",
            Verdict.PASS if kernel_result.ok else Verdict.FAIL,
            kernel_result.message,
        )
    )
    if not kernel_result.ok:
        # Every later stage measures the solid, and there is no sound solid to measure.
        for name in ("rules", "visual", "type"):
            reports.append(StageReport(name, Verdict.NOT_RUN, "no sound solid to measure"))
        return reports

    solid = _compile(dsl_text)
    rule_result = rules_stage.check(solid, instruction, cfg)
    reports.append(
        StageReport(
            "rules",
            Verdict.PASS if rule_result.ok else Verdict.FAIL,
            "; ".join(rule_result.violations),
        )
    )

    for name, runner in (
        ("visual", lambda: _visual(solid, before_solid, instruction, cfg, judge, renderer)),
        ("type", lambda: type_stage.check(before_solid, solid, classifier)),
    ):
        try:
            result = runner()
        except StageUnavailable as exc:
            reports.append(StageReport(name, Verdict.NOT_RUN, str(exc)))
        else:
            reports.append(
                StageReport(
                    name,
                    Verdict.PASS if result.ok else Verdict.FAIL,
                    getattr(result, "reason", "")
                    or f"{getattr(result, 'before_type', '')} -> {getattr(result, 'after_type', '')}",
                )
            )
    return reports


def _compile(dsl_text: str) -> Any:
    from dsl.compiler import FreeCADBackend, compile_program
    from dsl.parser import parse

    backend = FreeCADBackend()
    try:
        return compile_program(parse(dsl_text), backend)
    finally:
        backend.close()


def _visual(solid, before_solid, instruction: dict, cfg: dict, judge, renderer):
    if judge is None or renderer is None:
        raise StageUnavailable("visual review needs both a renderer and a local VLM; neither is configured")
    return visual_stage.check(
        renderer(before_solid),
        renderer(solid),
        str(instruction.get("text", "")),
        cfg,
        judge=judge,
    )


def feedback(reports: list[StageReport]) -> str:
    """Turn the failing stages into something a model can act on.

    Names the stage and what it measured, because "invalid" tells a model nothing about
    which part of its program to change.
    """
    failures = [report for report in reports if report.blocking]
    if not failures:
        return ""
    lines = [f"{report.name}: {report.detail or 'failed'}" for report in failures]
    return "The edit was rejected for these reasons:\n" + "\n".join(f"- {line}" for line in lines)


def run(dsl_text: str, instruction: dict, model: Any, cfg: dict, **stages: Any) -> RepairOutcome:
    """Run the verify → repair → (human) loop."""
    max_rounds = int(cfg.get("verify", {}).get("repair", {}).get("max_self_repair", 3))
    if model is not None:
        # Checked once, here, so a backend that does not implement the contract is named at
        # the boundary rather than surfacing as an AttributeError several frames inside the
        # loop. `model=None` stays legal: it means "verify only, escalate on failure".
        require_backend(model)
    current = dsl_text
    log: list[str] = []

    for attempt in range(max_rounds + 1):
        reports = _run_stages(current, instruction, cfg, **stages)
        ran = [r.name for r in reports if r.verdict is not Verdict.NOT_RUN]
        skipped = [r.name for r in reports if r.verdict is Verdict.NOT_RUN]

        if not any(report.blocking for report in reports):
            return RepairOutcome(
                resolved=True,
                rounds=attempt,
                final_dsl=current,
                failure_log=log,
                stages_run=ran,
                stages_skipped=skipped,
            )

        message = feedback(reports)
        log.append(message)
        if attempt == max_rounds or model is None:
            return RepairOutcome(
                resolved=False,
                rounds=attempt,
                final_dsl=current,
                escalated_to_human=True,
                failure_log=log,
                stages_run=ran,
                stages_skipped=skipped,
            )
        try:
            current = model.repair(current, instruction, message)
        except ModelUnavailable as exc:
            # A model that cannot answer has not rejected the edit; it has abstained.
            log.append(f"model unavailable: {exc}")
            return RepairOutcome(
                resolved=False,
                rounds=attempt,
                final_dsl=current,
                escalated_to_human=True,
                failure_log=log,
                stages_run=ran,
                stages_skipped=skipped,
            )

    raise AssertionError("unreachable: the loop returns on the last attempt")
