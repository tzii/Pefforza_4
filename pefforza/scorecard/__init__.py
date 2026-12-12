"""Reproducible measurements behind every claim Pefforza makes.

``python -m pefforza.scorecard`` writes ``scorecard.json``: each metric with
its sample size and 95% interval, plus the command, git commit, machine and
the native-solver commit behind the bundled data. ``compare`` refuses any
regression between two scorecards and ``render`` generates the README's
tables from one. The held-out set's leakage checks live in ``heldout`` and
``leakage``. See ``benchmarks/README.md``.
"""

from pefforza.scorecard.compare import compare, regressions, to_markdown
from pefforza.scorecard.run import PROFILES, SCHEMA_VERSION, Profile, run_scorecard

__all__ = [
    "PROFILES",
    "SCHEMA_VERSION",
    "Profile",
    "compare",
    "regressions",
    "run_scorecard",
    "to_markdown",
]
