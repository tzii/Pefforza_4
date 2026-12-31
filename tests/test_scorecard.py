"""Tests for the scorecard: statistics, perft, grading, compare rules, README rendering."""

from __future__ import annotations

import copy
import json
import logging
import re
from pathlib import Path

import pytest

from pefforza.agent.difficulty import ExactAgent, build_opponent
from pefforza.agent.oracle import OraclePosition, load_oracle_positions
from pefforza.agent.search import BitPosition
from pefforza.scorecard.__main__ import main
from pefforza.scorecard.compare import (
    BETTER,
    CHANGED,
    NEW,
    NOT_JUDGED,
    OK,
    REGRESSION,
    RETIRED,
    compare,
    failing_checks,
    format_value,
    regressions,
    to_markdown,
)
from pefforza.scorecard.grading import (
    grade,
    instrumented_impossible,
    is_critical,
    moves_text,
    rate,
    seconds_metric,
)
from pefforza.scorecard.perft import OEIS_A212693, count_positions, positions_at
from pefforza.scorecard.render import (
    BEGIN,
    END,
    RenderError,
    ground_truth_block,
    heldout_block,
    markers,
    render_text,
    strength_block,
)
from pefforza.scorecard.run import (
    PROFILES,
    _grade_parallel,
    _sha256,
    _worker_pool,
    machine_info,
    run_scorecard,
)
from pefforza.scorecard.run import RETIRED as RETIRED_METRICS
from pefforza.scorecard.stats import percentile, percentile_ci, wilson, zero_failure_bound

# ------------------------------------------------------------------ stats


def test_wilson_matches_reference_values():
    lo, hi = wilson(545, 546)
    assert lo == pytest.approx(0.98975, abs=1e-4)
    assert hi == pytest.approx(0.99968, abs=1e-4)
    assert wilson(0, 10)[0] == 0.0
    assert wilson(10, 10)[1] == 1.0


@pytest.mark.parametrize(("k", "n"), [(1, 0), (-1, 5), (6, 5)])
def test_wilson_rejects_impossible_counts(k, n):
    with pytest.raises(ValueError):
        wilson(k, n)


def test_zero_failure_bound_is_the_rule_of_three():
    assert zero_failure_bound(3000) < 3 / 3000
    assert zero_failure_bound(3000) == pytest.approx(3 / 3000, rel=0.01)
    with pytest.raises(ValueError):
        zero_failure_bound(0)


def test_percentile_ci_is_the_exact_order_statistic_interval():
    # The textbook 95% interval for the median of 100 values: 40th to 61st.
    assert percentile_ci(range(1, 101), 50) == (40, 61)
    # A p99 from 546 moves is bounded above only by the slowest move...
    assert percentile_ci(range(1, 547), 99)[1] == 546
    # ...and from 183 moves not at all.
    assert percentile_ci(range(1, 184), 99)[1] is None
    assert percentile_ci([5.0], 50) == (None, None)
    with pytest.raises(ValueError):
        percentile_ci([], 50)
    with pytest.raises(ValueError):
        percentile_ci([1.0], 100)


def test_percentile_nearest_rank():
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert percentile(values, 50) == 3.0
    assert percentile(values, 100) == 5.0
    assert percentile(values, 0) == 1.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile(values, 101)


# ------------------------------------------------------------------ perft


def test_perft_matches_oeis_through_ply_seven():
    assert count_positions(7) == list(OEIS_A212693[:8])


def test_perft_rejects_out_of_range_depth():
    with pytest.raises(ValueError):
        count_positions(len(OEIS_A212693))
    with pytest.raises(ValueError):
        count_positions(-1)
    with pytest.raises(ValueError):
        positions_at(-1)
    assert positions_at(1) == {(0, 1 << (7 * c)) for c in range(7)}


# ---------------------------------------------------------------- grading


def _position(moves: str, scores: list[int | None]) -> OraclePosition:
    return OraclePosition(moves=tuple(int(c) - 1 for c in moves), scores=tuple(scores))


def test_is_critical_needs_a_value_changing_move():
    assert not is_critical(_position("", [1, 1, 1, 1, 1, 1, 1]))
    assert is_critical(_position("", [-1, 0, 1, 2, 1, 0, -1]))
    assert moves_text(_position("4453", [0] * 7)) == "4453"


def test_grade_records_every_move():
    positions = [_position("", [-2, -1, 0, 1, 0, -1, -2])]

    def always_left(board, my_id, valid):
        return valid[0]

    graded = grade(always_left, positions)
    assert graded.n == 1
    move = graded.moves[0]
    assert (move.move, move.preserving, move.optimal, move.critical) == (0, False, False, True)
    assert graded.misses() == [""]
    assert graded.sources() == {}


def test_instrumented_impossible_reports_provenance():
    oracle = load_oracle_positions()
    opening = next(p for p in oracle if p.ply == 0)
    agent = instrumented_impossible()
    graded = grade(agent, [opening])
    assert graded.moves[0].source == "book"
    # An immediate win is answered by the safety net before the engine runs.
    win_now = _position("1212121"[:6], [None] * 7)
    agent(win_now.board(), win_now.to_move, list(range(7)))
    assert agent.source == "safety_net"


def test_refinement_timeout_only_affects_distance(monkeypatch):
    from pefforza.agent.search import RootResult
    from pefforza.scorecard import run as runner

    agent = instrumented_impossible()
    agent.inner.book = None
    monkeypatch.setattr(runner, "_agent", lambda *_: agent)
    position = _position("", [3, 4, 0, 0, 0, 0, 0])

    def measure(timed_out):
        monkeypatch.setattr(
            agent.inner.solver,
            "solve_root",
            lambda *a, **k: RootResult(
                0 if timed_out else 1, "proven_win", True, 15, 0.01, timed_out
            ),
        )
        return runner._graded_metrics("x", "impossible", [position], PROFILES["smoke"])

    fast, slow = measure(False), measure(True)
    assert slow["x.unfinished_proofs"]["value"] == 0
    assert slow["x.unfinished_refinements"]["value"] == 1
    assert slow["x.value_preserving"]["deterministic"] is True
    assert fast["x.exactly_optimal"]["deterministic"] is True
    assert slow["x.exactly_optimal"]["deterministic"] is False
    assert (
        _status(_card(fast), _card(slow, fingerprint="slower"), "x.exactly_optimal") == NOT_JUDGED
    )


def test_exact_agent_records_book_proof_and_fallback(caplog):
    caplog.set_level(logging.INFO, logger="pefforza.agent.difficulty")
    agent = ExactAgent(time_budget=5.0)
    agent(BitPosition.empty().to_board(), 1, list(range(7)))
    assert agent.last_decision is not None and agent.last_decision.source == "book"

    # A late position is proven well inside the budget.
    late = next(p for p in load_oracle_positions() if p.ply >= 30)
    board = late.board()
    agent(board, late.to_move, [c for c, s in enumerate(late.scores) if s is not None])
    assert agent.last_decision is not None and agent.last_decision.source == "proven"

    # Off book (no book), the empty board is not provable in 50 ms on either
    # backend: the agent falls back to the tactically-safe move.
    bookless = ExactAgent(time_budget=0.05, book=None)
    assert not caplog.records  # book and proof moves are not logged
    bookless(BitPosition.empty().to_board(), 1, list(range(7)))
    assert bookless.last_decision is not None and bookless.last_decision.source == "fallback"
    # Every unfinished proof is logged, with the time the search had: the
    # budget less the deadline margin (at most 37.5 ms of the 50).
    (record,) = caplog.records
    assert re.match(r"impossible: no proof within 0\.0[0-4] s at ply 0;", record.getMessage())


def test_rate_metric_shape():
    metric = rate(9, 10)
    assert metric["k"] == 9 and metric["n"] == 10 and metric["value"] == 0.9
    assert metric["deterministic"] is True
    assert "failure_upper95" not in metric
    assert rate(0, 0)["value"] is None


def test_a_perfect_rate_carries_its_failure_bound():
    # Zero mistakes in 3,000 supports "under 1 in 1,000"; in 1,000, under 3.
    assert rate(3000, 3000)["failure_upper95"] == pytest.approx(0.000998, abs=1e-6)
    assert rate(1000, 1000)["failure_upper95"] == pytest.approx(0.002991, abs=1e-6)


# ------------------------------------------------------------------- run


@pytest.fixture(scope="module")
def smoke_card():
    return run_scorecard(PROFILES["smoke"], "python -m pefforza.scorecard --profile smoke")


def test_smoke_scorecard_has_meta_and_metrics(smoke_card):
    meta = smoke_card["meta"]
    assert meta["profile"] == "smoke"
    assert meta["native_solver"]["commit"].startswith("d6ba50d")
    assert set(meta["data"]) == {
        "oracle_positions.json",
        "heldout_positions.json",
        "neural_training_keys.xz",
        "opening_book.xz",
        "notebook_model.zip",
        "uci-connect-4/connect+4.zip",
        "pons-benchmark/SHA256SUMS",
    }
    assert not any(key.startswith("pons.") for key in smoke_card["metrics"])  # no download
    metrics = smoke_card["metrics"]
    assert metrics["perft.matches_oeis_a212693"]["value"] is True
    assert metrics["oracle.line.impossible.value_preserving"]["kind"] == "rate"
    assert "oracle.line.impossible.unfinished_proofs" in metrics
    assert "oracle.random.medium.exactly_optimal" in metrics
    assert metrics["tromp.positions_match_rules"]["value"] is True
    assert metrics["tromp.solver.wrong"]["value"] == 0
    assert metrics["tromp.moves.impossible.every_move_preserving"]["value"] is True
    assert metrics["tromp.moves.impossible.value_preserving"]["n"] == 126  # every 100th
    assert metrics["tromp.moves.impossible.sample"]["value"] == {"stride": 100, "of": 12_574}
    assert "tromp.moves.impossible.exactly_optimal" not in metrics  # labels are win/draw/loss
    assert "tromp.moves.impossible.unfinished_refinements" not in metrics
    assert "tromp.moves.impossible.latency_max" in metrics
    assert "tromp.moves.impossible.latency_p99" not in metrics  # only timer noise
    assert metrics["heldout.disjoint"]["value"] is True
    assert metrics["heldout.impossible.value_preserving"]["n"] == 10  # every 300th
    assert metrics["heldout.medium.sample"]["value"] == {"stride": 30, "of": 3000}
    assert not any(key.startswith("oracle.line.neural.") for key in metrics)
    assert meta["retired"] == RETIRED_METRICS
    json.dumps(smoke_card)  # serializable as written


def test_full_profile_grades_neural_on_the_heldout_set_only():
    full = PROFILES["full"]
    assert "neural" not in full.tiers
    assert dict(full.heldout_strides) == {
        "impossible": 3,
        "neural": 1,
        "hard": 1,
        "medium": 1,
        "easy": 1,
    }


def test_worker_processes_give_the_same_hard_moves(monkeypatch):
    # In reverse, in pieces of 4 and in two processes: neither the positions
    # graded before nor the split may change a move of `hard`.
    monkeypatch.setattr("pefforza.scorecard.run.PARALLEL_CHUNK", 4)
    positions = [p for p in load_oracle_positions() if p.ply >= 14][::25]
    assert len(positions) > 8
    expected = [m.move for m in grade(build_opponent("hard"), positions).moves]
    with _worker_pool(2) as pool:
        assert pool is not None
        graded = _grade_parallel(pool, "hard", positions[::-1])
    assert [m.position for m in graded.moves] == positions[::-1]
    assert [m.move for m in graded.moves] == expected[::-1]


def test_one_job_grades_in_this_process_and_zero_is_refused():
    with _worker_pool(1) as pool:
        assert pool is None
    with pytest.raises(ValueError, match="jobs"), _worker_pool(0):
        pass
    with pytest.raises(SystemExit):
        main(["--jobs", "0"])


def test_machine_fingerprint_names_os_cpu_and_python():
    info = machine_info()
    assert str(info["fingerprint"]).startswith(str(info["os"]))
    assert "py3." in str(info["fingerprint"])


def test_text_data_hash_ignores_checkout_line_endings(tmp_path: Path):
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(b'{"a": 1,\n "b": 2}\n')
    crlf.write_bytes(b'{"a": 1,\r\n "b": 2}\r\n')
    assert _sha256(lf, text=True) == _sha256(crlf, text=True)
    assert _sha256(lf) != _sha256(crlf)


# --------------------------------------------------------------- compare


def _card(metrics: dict, fingerprint: str = "m1", profile: str = "full") -> dict:
    return {
        "meta": {"profile": profile, "machine": {"fingerprint": fingerprint}, "git": {}},
        "metrics": metrics,
    }


def _rate(k: int, n: int, deterministic: bool = True) -> dict:
    return rate(k, n, deterministic=deterministic)


def _status(base: dict, head: dict, name: str = "m") -> str:
    return {r.name: r.status for r in compare(base, head)}[name]


def test_deterministic_rate_may_not_drop():
    assert _status(_card({"m": _rate(9, 10)}), _card({"m": _rate(8, 10)})) == REGRESSION
    assert _status(_card({"m": _rate(9, 10)}), _card({"m": _rate(9, 10)})) == OK
    assert _status(_card({"m": _rate(9, 10)}), _card({"m": _rate(10, 10)})) == BETTER


def test_clock_dependent_rate_is_judged_on_the_same_machine_only():
    base = _card({"m": _rate(540, 546, deterministic=False)})
    noisy = _card({"m": _rate(538, 546, deterministic=False)})
    worse = _card({"m": _rate(500, 546, deterministic=False)})
    assert _status(base, noisy) == OK
    assert _status(base, worse) == REGRESSION
    assert _status(base, _card({"m": _rate(500, 546, False)}, fingerprint="m2")) == NOT_JUDGED


def test_timings_from_another_search_backend_are_not_judged():
    base = _card({"m": _rate(540, 546, deterministic=False)})
    base["meta"]["solver_backend"] = "python"
    head = _card({"m": _rate(500, 546, deterministic=False)})
    head["meta"]["solver_backend"] = "c"
    assert _status(base, head) == NOT_JUDGED
    head["meta"]["solver_backend"] = "python"
    assert _status(base, head) == REGRESSION
    head["meta"]["solver_backend"] = "c"
    assert "c solver" in to_markdown(base, head, [])


def test_changed_sample_and_profile_are_not_judged():
    assert _status(_card({"m": _rate(9, 10)}), _card({"m": _rate(5, 20)})) == NOT_JUDGED
    assert (
        _status(_card({"m": _rate(9, 10)}), _card({"m": _rate(1, 10)}, profile="smoke"))
        == NOT_JUDGED
    )


def test_checks_counts_seconds_and_info():
    check = {"kind": "check", "value": True}
    failing = {"kind": "check", "value": False}
    assert _status(_card({"m": check}), _card({"m": failing})) == REGRESSION
    assert _status(_card({"m": failing}), _card({"m": check})) == BETTER

    def count(v, det=True):
        return {"kind": "count", "value": v, "better": "lower", "deterministic": det}

    assert _status(_card({"m": count(0)}), _card({"m": count(1)})) == REGRESSION
    assert _status(_card({"m": count(4, False)}), _card({"m": count(6, False)})) == OK
    assert _status(_card({"m": count(4, False)}), _card({"m": count(20, False)})) == REGRESSION
    assert _status(_card({"m": count(4)}), _card({"m": count(2)})) == BETTER

    def secs(v, ci=None, limit=None):
        return seconds_metric(v, ci95=ci, limit=limit)

    # A percentile is judged against the baseline's interval, same machine only.
    base = _card({"m": secs(0.3, ci=(0.2, 2.5))})
    assert _status(base, _card({"m": secs(0.39)})) == OK  # the CI flake: noise
    assert _status(base, _card({"m": secs(2.6)})) == REGRESSION
    assert _status(base, _card({"m": secs(0.1)})) == BETTER
    assert _status(base, _card({"m": secs(9.0)}, fingerprint="m2")) == NOT_JUDGED
    unbounded = _card({"m": secs(3.0, ci=(1.0, None))})
    assert _status(unbounded, _card({"m": secs(30.0)})) == OK
    assert _status(_card({"m": secs(1.0)}), _card({"m": secs(2.0)})) == NOT_JUDGED
    # The maximum is held to the move budget on any machine, with no allowance.
    capped = _card({"m": secs(2.5, limit=3.0)})
    assert _status(capped, _card({"m": secs(2.99, limit=3.0)}, "m2")) == OK
    assert _status(capped, _card({"m": secs(3.0, limit=3.0)}, "m2")) == OK
    assert _status(capped, _card({"m": secs(3.0009, limit=3.0)}, "m2")) == REGRESSION

    info = {"kind": "info", "value": [1]}
    assert _status(_card({"m": info}), _card({"m": {"kind": "info", "value": [2]}})) == CHANGED
    assert _status(_card({"m": info}), _card({"m": check})) == NOT_JUDGED


def test_new_and_removed_metrics():
    rows = compare(_card({"old": _rate(1, 1)}), _card({"fresh": _rate(1, 1)}))
    status = {r.name: r.status for r in rows}
    assert status == {"fresh": NEW, "old": REGRESSION}
    assert [r.name for r in regressions(rows)] == ["old"]


def test_a_failing_check_regresses_without_a_baseline():
    """Review finding: a new check that failed on its first run was only
    "new", so the pull request that added it stayed green."""
    passing, failing = {"kind": "check", "value": True}, {"kind": "check", "value": False}
    head = _card({"fresh_ok": passing, "fresh_bad": failing})
    status = {r.name: r.status for r in compare(_card({}), head)}
    assert status == {"fresh_ok": NEW, "fresh_bad": REGRESSION}
    # Nor does another profile excuse it.
    other = _card({"fresh_bad": passing})
    other["meta"]["profile"] = "other"
    (row,) = compare(other, _card({"fresh_bad": failing}))
    assert (row.status, row.note) == (REGRESSION, "check fails")
    assert failing_checks(head) == ["fresh_bad"]


def test_cli_compare_without_a_baseline_still_fails_a_failing_check(tmp_path: Path, capsys):
    head = tmp_path / "head.json"
    head.write_text(json.dumps(_card({"bad": {"kind": "check", "value": False}})), "utf-8")
    assert main(["compare", str(tmp_path / "missing.json"), str(head)]) == 1
    assert "**check fails**: `bad`" in capsys.readouterr().out


def test_every_move_preserving_check(monkeypatch):
    """One lost value on the game lines fails a check, which compare judges
    on any machine, unlike the clock-dependent rate."""
    import pefforza.scorecard.run as run_module

    lines = [p for p in load_oracle_positions() if p.source == "line" and is_critical(p)][:3]
    assert len(lines) == 3

    def column(p: OraclePosition, keeps: bool) -> int:
        legal = [c for c, s in enumerate(p.scores) if s is not None]
        return next(c for c in legal if p.preserves_value(c) == keeps)

    def graded(moves: list[int], prefix: str = "oracle.line.impossible"):
        replies = iter(moves)
        monkeypatch.setattr(
            run_module, "_agent", lambda tier, profile: lambda board, me, valid: next(replies)
        )
        return run_module._graded_metrics(prefix, "medium", lines, PROFILES["smoke"])

    best = [column(p, True) for p in lines]
    one_lost = [column(lines[0], False), *best[1:]]
    check = graded(one_lost)["oracle.line.impossible.every_move_preserving"]
    assert check == {"kind": "check", "value": False, "k": 2, "n": 3}
    assert graded(best)["oracle.line.impossible.every_move_preserving"]["value"] is True
    assert not any(n.endswith("every_move_preserving") for n in graded(best, "oracle.random.x"))


def test_a_declared_retirement_is_not_a_regression():
    base = _card({"oracle.line.neural.value_preserving": _rate(9, 10), "other": _rate(1, 1)})
    head = _card({})
    head["meta"]["retired"] = {"oracle.line.neural.": "trained on it"}
    rows = {r.name: r for r in compare(base, head)}
    assert rows["oracle.line.neural.value_preserving"].status == RETIRED
    assert rows["oracle.line.neural.value_preserving"].note == "trained on it"
    assert rows["other"].status == REGRESSION  # retiring one prefix retires nothing else
    text = to_markdown(base, head, list(rows.values()))
    assert "| retired: trained on it |" in text


def test_markdown_lists_regressions():
    base, head = _card({"m": _rate(9, 10)}), _card({"m": _rate(8, 10)})
    text = to_markdown(base, head, compare(base, head))
    assert "1 regression" in text and "**REGRESSION**" in text and "`m`" in text
    calm = to_markdown(base, base, compare(base, base))
    assert "No regressions" in calm


def test_format_value_covers_every_kind():
    assert format_value(_rate(545, 546)) == "545/546 = 99.8% (99.0-100%)"
    assert format_value(rate(0, 0)) == "n = 0"
    assert format_value({"kind": "check", "value": False}) == "FAIL"
    assert format_value({"kind": "seconds", "value": 1.23456}) == "1.235 s"
    assert format_value(seconds_metric(0.3, ci95=(0.2, None))) == "0.300 s (0.200-?)"
    assert format_value({"kind": "info", "value": "x" * 80}).endswith("...")
    assert format_value({"kind": "count", "value": 3}) == "3"
    assert format_value(None) == "-"


# ---------------------------------------------------------------- render


def test_render_replaces_only_the_marked_block(smoke_card):
    text = f"intro\n{BEGIN}\nstale\n{END}\noutro\n"
    rendered = render_text(text, smoke_card)
    assert rendered.startswith("intro\n" + BEGIN + "\n| Tier |")
    assert rendered.endswith(END + "\noutro\n")
    assert "stale" not in rendered
    assert render_text(rendered, smoke_card) == rendered
    with pytest.raises(RenderError):
        render_text("no markers here", smoke_card)
    with pytest.raises(RenderError, match="unbalanced"):
        render_text(f"{END}\n{BEGIN}\n", smoke_card)


def test_render_names_the_search_backend(smoke_card):
    card = copy.deepcopy(smoke_card)
    for backend, label in (("c", "compiled search core"), ("python", "pure-Python search")):
        card["meta"]["solver_backend"] = backend
        assert f", {label})" in render_text(f"{BEGIN}\n{END}\n", card)
    del card["meta"]["solver_backend"]  # scorecards from before the field
    assert "search core" not in render_text(f"{BEGIN}\n{END}\n", card)


def test_render_fills_every_block_present(smoke_card):
    begin, end = markers("ground-truth")
    text = f"{BEGIN}\n{END}\nmiddle\r\n{begin}\nold\n{end}\n"
    rendered = render_text(text, smoke_card)
    assert "| `impossible` |" in rendered and "middle" in rendered
    assert "Tromp's database[^tromp], 67,557 positions | pass |" in rendered
    assert (
        "| `impossible`: moves that keep the win/draw/loss value | every 100th of 12,574 "
        "earlier positions Tromp's database can judge | 126/126 = 100%"
    ) in rendered
    assert "\r\n| Check | Against | Result |\r\n" in rendered  # keeps CRLF files CRLF
    only_ground_truth = render_text(f"{begin}\n{end}\n", smoke_card)
    assert "| Tier |" not in only_ground_truth


def test_ground_truth_block_without_tromp_metrics(smoke_card):
    card = copy.deepcopy(smoke_card)
    card["metrics"] = {k: v for k, v in card["metrics"].items() if not k.startswith("tromp.")}
    block = ground_truth_block(card)
    assert "OEIS A212693" in block and "Tromp" not in block


def test_strength_block_reports_fallbacks_and_misses(smoke_card):
    block = strength_block(smoke_card)
    assert "`impossible`" in block and "`medium`" in block
    assert "| `neural` |" not in block  # graded on the held-out set only
    assert "`neural` is not in this table: 352 of the 686 oracle positions" in block
    assert "came from the budget fallback" in block
    card = copy.deepcopy(smoke_card)
    card["metrics"]["oracle.line.impossible.misses"]["value"] = ["4444"]
    assert "`4444`" in strength_block(card)
    # An older scorecard's oracle grades of `neural` are never shown.
    card["metrics"]["oracle.line.neural.value_preserving"] = rate(526, 546)
    assert "| `neural` |" not in strength_block(card)


def test_heldout_block(smoke_card):
    block = heldout_block(smoke_card)
    assert block.startswith("3,000 positions between plies 12 and 30")
    assert "training set and the oracle: pass." in block
    assert "| `impossible` | every 300th (n = 10) |" in block
    assert "| `medium` | every 30th (n = 100) |" in block
    assert "`impossible`: add `--oracle-stride 300`" in block
    card = copy.deepcopy(smoke_card)
    card["metrics"]["heldout.medium.sample"]["value"]["stride"] = 1
    card["metrics"]["heldout.impossible.misses"]["value"] = ["44444444444444"]
    card["metrics"]["heldout.medium.value_preserving"] = rate(3000, 3000)
    block = heldout_block(card)
    assert "| `medium` | all 3,000 |" in block
    assert "It lost the value in 1 position, at ply 14 (listed in" in block
    card["metrics"]["heldout.impossible.misses"]["value"] = ["4" * 12, "1234567123456"]
    assert "in 2 positions, all between plies 12 and 13 (listed" in heldout_block(card)
    card["metrics"]["heldout.impossible.misses"]["value"] = []
    assert "It lost the value in no position." in heldout_block(card)
    assert "`medium` kept the value in all 3,000 positions" in block
    assert "below 1.0 in 1,000 (one-sided 95%)" in block
    del card["metrics"]["heldout.disjoint"]
    assert heldout_block(card) == "Not measured by this scorecard."


# ------------------------------------------------------------------- CLI


def test_cli_run_compare_render(tmp_path: Path):
    out = tmp_path / "scorecard.json"
    assert main(["--profile", "smoke", "--out", str(out)]) == 0
    # A file compared with itself has no regression, except a move over its
    # time limit, which fails on its own (unit-tested on fixed values above).
    # The smoke profile's 0.2 s budget keeps only 50 ms back from the search,
    # about one stall of a shared CI runner, so this wiring test caps the
    # measured times at their limit instead of grading the runner.
    timed = json.loads(out.read_text(encoding="utf-8"))
    for metric in timed["metrics"].values():
        if metric.get("limit") is not None:
            metric["value"] = min(metric["value"], metric["limit"])
    # Nor does 0.2 s let the pure-Python search prove every sampled game line
    # (one needs about 2 s), so there the check on them measures the CPU too.
    if timed["meta"]["solver_backend"] == "python":
        timed["metrics"]["oracle.line.impossible.every_move_preserving"]["value"] = True
    same = tmp_path / "same.json"
    same.write_text(json.dumps(timed), encoding="utf-8")
    assert main(["compare", str(same), str(same)]) == 0
    assert main(["compare", str(tmp_path / "missing.json"), str(same)]) == 0

    worse = json.loads(out.read_text(encoding="utf-8"))
    worse["metrics"]["perft.matches_oeis_a212693"]["value"] = False
    bad = tmp_path / "worse.json"
    bad.write_text(json.dumps(worse), encoding="utf-8")
    assert main(["compare", str(out), str(bad)]) == 1

    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n{BEGIN}\nold\n{END}\n", encoding="utf-8")
    assert main(["render", str(readme), "--scorecard", str(out), "--check"]) == 1
    assert main(["render", str(readme), "--scorecard", str(out)]) == 0
    assert main(["render", str(readme), "--scorecard", str(out), "--check"]) == 0
    readme.write_text("no markers", encoding="utf-8")
    assert main(["render", str(readme), "--scorecard", str(out)]) == 2
