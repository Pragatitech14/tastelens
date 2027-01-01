"""Write evaluation results as JSON for machines and Markdown for people."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from tastelens.evaluation.runner import CUTOFF, SystemResult
from tastelens.evaluation.stats import Estimate


@dataclass(frozen=True, slots=True)
class RunInfo:
    """Facts needed to reproduce or question a result."""

    split: str
    users: int
    reference: str
    tail_definition: str
    llm_model: str | None
    reasoning_effort: str | None
    cost_usd: Decimal
    dataset: dict[str, Any]


def build_report(
    info: RunInfo, results: Sequence[SystemResult], final: str, rivals: Sequence[str]
) -> dict[str, Any]:
    """Create a JSON-serialisable report.

    Every system is compared with the reference. The final system, if it was run, is also compared
    with each rival.
    """
    by_name = {result.name: result for result in results}
    reference = by_name[info.reference]
    chosen = by_name.get(final)
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "cutoff": CUTOFF,
        **asdict(info),
        "cost_usd": str(info.cost_usd),
        "systems": [_system_entry(result, reference) for result in results],
        "final_system": final if chosen else None,
        "final_comparisons": [_comparison(chosen, by_name[name]) for name in rivals]
        if chosen
        else [],
    }


def _comparison(chosen: SystemResult, rival: SystemResult) -> dict[str, Any]:
    tail = chosen.tail_gain_over(rival)
    return {
        "rival": rival.name,
        "ndcg_gain": asdict(chosen.ndcg_gain_over(rival)),
        "tail_gain": asdict(tail) if tail else None,
    }


def _system_entry(result: SystemResult, reference: SystemResult) -> dict[str, Any]:
    gain = None if result is reference else asdict(result.ndcg_gain_over(reference))
    tail = result.tail_recall
    return {
        "name": result.name,
        "recall": asdict(result.recall),
        "ndcg": asdict(result.ndcg),
        "tail_recall": asdict(tail) if tail else None,
        "ndcg_gain": gain,
        "distinct_games": result.distinct_games,
        "failures": result.failures,
        "counters": dict(result.counters),
    }


def to_markdown(report: dict[str, Any]) -> str:
    """Render the comparison table."""
    k = report["cutoff"]
    lines = [
        f"Split: **{report['split']}**, users: **{report['users']}**, "
        f"model: **{report['llm_model'] or 'none'}**, new API cost: **${report['cost_usd']}**.",
        "",
        f"| System | Recall@{k} | NDCG@{k} | Tail recall@{k} | NDCG gain vs {report['reference']} "
        "| Distinct games | Failures |",
        "|---|---|---|---|---|---|---|",
    ]
    for system in report["systems"]:
        lines.append(
            f"| {system['name']} | {_cell(system['recall'])} | {_cell(system['ndcg'])} "
            f"| {_cell(system['tail_recall'])} | {_gain_cell(system['ndcg_gain'])} "
            f"| {system['distinct_games']} | {system['failures']} |"
        )
    if report["final_comparisons"]:
        lines += [
            "",
            f"Final version, `{report['final_system']}`, compared with:",
            "",
            "| Rival | NDCG gain | Tail recall gain |",
            "|---|---|---|",
        ]
        lines += [
            f"| {c['rival']} | {_gain_cell(c['ndcg_gain'])} | {_gain_cell(c['tail_gain'])} |"
            for c in report["final_comparisons"]
        ]
    lines += [
        "",
        "Brackets show 95% bootstrap confidence intervals. An asterisk marks a paired difference "
        "whose interval excludes zero, without correction for multiple comparisons. "
        f"{report['tail_definition']}",
    ]
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], directory: Path, name: str) -> Path:
    """Save both formats and return the Markdown path."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown = directory / f"{name}.md"
    markdown.write_text(to_markdown(report), encoding="utf-8")
    return markdown


def _gain_cell(gain: dict[str, float] | None) -> str:
    marker = " *" if gain and Estimate(**gain).excludes_zero else ""
    return _cell(gain, sign="+") + marker


def _cell(estimate: dict[str, float] | None, *, sign: str = "") -> str:
    if estimate is None:
        return "n/a"
    value, low, high = (format(estimate[key], f"{sign}.3f") for key in ("value", "low", "high"))
    return f"{value} [{low}, {high}]"
