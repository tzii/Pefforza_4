"""Compare two scorecards: no metric may regress.

Rules, per metric kind:

* ``check`` - must be true in the new scorecard, always: also when the
  baseline lacks it (a new check) or was measured with another profile.
* ``rate`` - if both runs are deterministic (no move depended on the clock)
  the count of successes may not drop. Otherwise the runs are only judged on
  the same machine, and a drop below the baseline's 95% lower bound fails.
  A different sample size means the dataset changed: shown, not judged.
* ``count`` (lower is better) - deterministic counts may not grow; clock-
  dependent ones are judged on the same machine with a noise allowance.
* ``seconds`` - a timing with a ``limit`` (the maximum move time, limited
  by the move budget) fails above 110% of it, on any machine. A timing with
  a 95% interval (latency percentiles) is judged on the same machine only
  and fails above the baseline's upper bound. Other timings are not judged:
  two CI runs of the same code on the same CPU model differ by over 25% at
  p99, so a fixed tolerance mostly reports noise.
* ``info`` - reported when it changes, never judged.

A metric that disappears counts as a regression: removing a measurement
must not hide one. The only exception is a metric the new scorecard
declares retired (``meta.retired``: name prefix -> reason, from
``pefforza.scorecard.run.RETIRED``); it is reported with its reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

Metric = dict[str, Any]

OK, BETTER, REGRESSION, NEW, NOT_JUDGED, CHANGED, RETIRED = (
    "ok",
    "better",
    "regression",
    "new",
    "not judged",
    "changed",
    "retired",
)
_LABEL = {
    OK: "ok",
    BETTER: "better",
    REGRESSION: "**REGRESSION**",
    NEW: "new",
    NOT_JUDGED: "not judged",
    CHANGED: "changed",
    RETIRED: "retired",
}


@dataclass(frozen=True)
class Row:
    name: str
    base: Metric | None
    head: Metric | None
    status: str
    note: str = ""


def _same_machine(base: dict[str, Any], head: dict[str, Any]) -> bool:
    """Same hardware and the same search backend, so timings are comparable."""
    try:
        same_hardware = (
            base["meta"]["machine"]["fingerprint"] == head["meta"]["machine"]["fingerprint"]
        )
    except KeyError:
        return False
    backend = "solver_backend"
    return bool(same_hardware and base["meta"].get(backend) == head["meta"].get(backend))


def _judge(base: Metric, head: Metric, same_machine: bool) -> tuple[str, str]:
    kind = head.get("kind")
    if kind != base.get("kind"):
        return NOT_JUDGED, "metric kind changed"
    if kind == "info":
        return (OK, "") if base.get("value") == head.get("value") else (CHANGED, "")
    if kind == "check":
        if not head.get("value"):
            return REGRESSION, "check fails"
        return (OK, "") if base.get("value") else (BETTER, "check now passes")
    if kind == "seconds":
        return _judge_seconds(base, head, same_machine)
    deterministic = bool(base.get("deterministic", True) and head.get("deterministic", True))
    if not deterministic and not same_machine:
        return NOT_JUDGED, "depends on CPU speed; different machine"
    if kind == "rate":
        if base.get("value") is None or head.get("value") is None:
            return NOT_JUDGED, "empty sample"
        if base["n"] != head["n"]:
            return NOT_JUDGED, f"sample size changed ({base['n']} -> {head['n']})"
        if head["k"] > base["k"]:
            return BETTER, ""
        if head["k"] == base["k"]:
            return OK, ""
        if deterministic:
            return REGRESSION, ""
        if head["value"] < base["ci95"][0]:
            return REGRESSION, "below the baseline's 95% interval"
        return OK, "within run-to-run noise"
    if kind == "count":
        b, h = base["value"], head["value"]
        if h < b:
            return BETTER, ""
        if h == b:
            return OK, ""
        if deterministic or h > b + 2 * math.sqrt(b) + 1:
            return REGRESSION, ""
        return OK, "within run-to-run noise"
    return NOT_JUDGED, f"unknown kind {kind!r}"


# The maximum move time may exceed the budget by this factor: the search
# notices the deadline between nodes, never exactly on it.
LIMIT_SLACK = 1.10


def _judge_seconds(base: Metric, head: Metric, same_machine: bool) -> tuple[str, str]:
    h = head["value"]
    limit = head.get("limit")
    if limit is not None:
        if h > LIMIT_SLACK * limit:
            return REGRESSION, f"above the {limit:g} s budget"
        return OK, f"within the {limit:g} s budget"
    if not same_machine:
        return NOT_JUDGED, "different machine"
    interval = base.get("ci95")
    if interval is None:
        return NOT_JUDGED, "no interval in the baseline"
    lower, upper = interval
    if upper is not None and h > upper:
        return REGRESSION, "above the baseline's 95% interval"
    if lower is not None and h < lower:
        return BETTER, "below the baseline's 95% interval"
    return OK, ""


def compare(base: dict[str, Any], head: dict[str, Any]) -> list[Row]:
    same_machine = _same_machine(base, head)
    profiles_match = base.get("meta", {}).get("profile") == head.get("meta", {}).get("profile")
    rows = []
    base_metrics: dict[str, Metric] = base.get("metrics", {})
    head_metrics: dict[str, Metric] = head.get("metrics", {})
    for name, head_metric in head_metrics.items():
        base_metric = base_metrics.get(name)
        if is_failing_check(head_metric):
            # A failing check needs no baseline: it is wrong on its own.
            rows.append(Row(name, base_metric, head_metric, REGRESSION, "check fails"))
            continue
        if base_metric is None:
            rows.append(Row(name, None, head_metric, NEW))
            continue
        if not profiles_match:
            rows.append(Row(name, base_metric, head_metric, NOT_JUDGED, "different profile"))
            continue
        status, note = _judge(base_metric, head_metric, same_machine)
        rows.append(Row(name, base_metric, head_metric, status, note))
    retired: dict[str, str] = head.get("meta", {}).get("retired", {}) or {}
    for name, base_metric in base_metrics.items():
        if name in head_metrics:
            continue
        reason = next((why for prefix, why in retired.items() if name.startswith(prefix)), None)
        if reason is None:
            rows.append(Row(name, base_metric, None, REGRESSION, "metric removed"))
        else:
            rows.append(Row(name, base_metric, None, RETIRED, reason))
    return rows


def is_failing_check(metric: Metric) -> bool:
    return metric.get("kind") == "check" and not metric.get("value")


def failing_checks(card: dict[str, Any]) -> list[str]:
    """Names of the checks that fail in ``card``, judged without a baseline."""
    return [name for name, m in card.get("metrics", {}).items() if is_failing_check(m)]


def regressions(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.status == REGRESSION]


def format_value(metric: Metric | None) -> str:
    if metric is None:
        return "-"
    kind, value = metric.get("kind"), metric.get("value")
    if kind == "rate":
        if value is None:
            return "n = 0"
        lo, hi = metric["ci95"]
        return f"{metric['k']}/{metric['n']} = {_pct(value)} ({_pct(lo, '')}-{_pct(hi)})"
    if kind == "check":
        return "pass" if value else "FAIL"
    if kind == "seconds":
        interval = metric.get("ci95")
        if interval is None:
            return f"{value:.3f} s"
        lo, hi = ("?" if v is None else f"{v:.3f}" for v in interval)
        return f"{value:.3f} s ({lo}-{hi})"
    if kind == "info":
        text = str(value)
        return text if len(text) <= 60 else text[:57] + "..."
    return str(value)


def _pct(value: float, suffix: str = "%") -> str:
    text = f"{100 * value:.1f}"
    return ("100" if text == "100.0" else text) + suffix


def to_markdown(base: dict[str, Any], head: dict[str, Any], rows: list[Row]) -> str:
    def describe(card: dict[str, Any]) -> str:
        meta = card.get("meta", {})
        git = meta.get("git", {}) or {}
        machine = meta.get("machine", {}) or {}
        sha = (git.get("sha") or "unknown")[:10] + (" (dirty)" if git.get("dirty") else "")
        backend = meta.get("solver_backend")
        return (
            f"`{sha}`, profile `{meta.get('profile')}`, {machine.get('cpu')} "
            f"({machine.get('os')}, Python {machine.get('python')}"
            + (f", {backend} solver" if backend else "")
            + ")"
        )

    bad = regressions(rows)
    lines = [
        "## Scorecard",
        "",
        f"- **Before:** {describe(base)}",
        f"- **After:** {describe(head)}",
        "",
        (
            f"**{len(bad)} regression(s).**"
            if bad
            else "**No regressions.** "
            + ", ".join(
                f"{sum(r.status == s for r in rows)} {s}"
                for s in (BETTER, OK, NEW, NOT_JUDGED, RETIRED)
            )
        ),
        "",
        "| Metric | Before | After | |",
        "|---|---|---|---|",
    ]
    for row in rows:
        kind = (row.head or row.base or {}).get("kind")
        if kind == "info" and row.status == OK:
            continue
        status = _LABEL[row.status] + (f": {row.note}" if row.note else "")
        lines.append(
            f"| `{row.name}` | {format_value(row.base)} | {format_value(row.head)} | {status} |"
        )
    return "\n".join(lines) + "\n"


__all__ = ["Row", "compare", "format_value", "regressions", "to_markdown"]
