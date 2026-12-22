# Contributing

Thanks for your interest in Pefforza. Quick guide so your changes land smoothly.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate         # Windows
source .venv/bin/activate      # macOS / Linux
pip install -e ".[dev]"
```

With a C compiler available, the install also builds the solver's C
extension (`pefforza/_csolver.c`); without one everything still works on
the slower pure-Python search, and `tests/test_csolver.py` skips (CI sets
`PEFFORZA_REQUIRE_CSOLVER=1`, so there it fails instead). Rebuild after
editing the C file with `pip install -e .`. The C search is a port of
`PerfectSolver._negamax`: change both together, since the tests require
the same node counts and values from each.

## Workflow

1. Branch from `main`.
2. Make your change in small, logical commits.
3. Run the quality gate locally:

   ```bash
   python -m ruff check .
   python -m ruff format --check .
   python -m mypy
   node --test tests/test_preview_motion.mjs   # only if you changed scripts/preview_gui.*
   python -m pytest --cov=pefforza
   ```

   Coverage must stay at or above `fail_under` in `pyproject.toml`; raise
   that floor when you improve coverage, never lower it.

4. Add a line under `## [Unreleased]` in `CHANGELOG.md` for user-visible
   changes.
5. Open a pull request. CI runs the same checks on Python 3.10–3.13
   (Ubuntu) and on Windows and macOS.

## Style

- Code follows `ruff` defaults plus the rules listed in `pyproject.toml`.
- Public API additions deserve a short docstring and a test.
- Keep changes minimal and focused — see `AGENTS.md` for the full conventions.

## Regenerating bundled data

The opening book, the oracle set, the neural-tier teacher data and the
held-out set are built offline with Pascal Pons' native solver (AGPL-3.0,
like this project); the build instructions are in
`scripts/native_solver.py`. The scripts are seeded and deterministic (the
training step on a given platform and library versions; its archive is
not byte-identical, and the bundled checkpoint predates the seeded initial
weights, so retraining it gives a comparable, not identical, network):

```bash
python scripts/build_opening_book.py --solver path/to/c4solver --max-ply 17 --all-ply 8
python scripts/build_oracle_set.py   --solver path/to/c4solver
python scripts/build_teacher_set.py  --solver path/to/c4solver --games 30000 --out teacher.npz
python -m pefforza.agent.train --teacher teacher.npz --epochs 12     --out pefforza/agent/models/notebook_model.zip
python scripts/build_training_keys.py --teacher teacher.npz
python scripts/build_heldout_set.py  --solver path/to/c4solver
```

The weights of the `hard` tier's evaluation are fitted the same way:
`python scripts/fit_hard_evaluation.py --solver path/to/c4solver` prints the
tables of `pefforza/agent/search/heuristic.py`.

`teacher.npz` is too large to commit; `build_training_keys.py` keeps the
canonical keys of its positions, with the SHA-256 of the file and of the
model, in `pefforza/agent/data/neural_training_keys.xz`. The held-out set
records the SHA-256 of the book, the oracle, the teacher data, its keys and the model
it is disjoint from, so after rebuilding any of them, rebuild the training
keys (if the model changed) and the held-out set too: `tests/test_heldout.py`
and the scorecard fail until you do.

After regenerating, open a pull request: CI re-runs the scorecard and
fails on any regression. If the numbers improve, commit the CI `scorecard`
artifact as `benchmarks/scorecard.json` and regenerate the README tables
with `python -m pefforza.scorecard render README.md`
([benchmarks/README.md](benchmarks/README.md)); never type them by hand.

## External datasets

Ground truth from outside the project lives in
`pefforza/scorecard/ground-truth/<name>/`, one directory per dataset, with
a `README.md` (source, license, citation, how it is used), a `LICENSE.md`
notice and a `SHA256SUMS` file that the scorecard enforces. These files are
downloaded, not generated: never edit them. Adding a dataset, or shipping
one in the wheel, is a licensing decision for the maintainer; record the
license in `pyproject.toml` (`license` and `license-files`) when the data
ships.

## Releasing

1. Move the `## [Unreleased]` entries into a new `## [X.Y.Z] - YYYY-MM-DD`
   section of `CHANGELOG.md` and set `version = "X.Y.Z"` in `pyproject.toml`.
   The CI `Wheel smoke test` job fails until the version has a dated,
   non-empty section (`python scripts/changelog_section.py X.Y.Z`, the same
   check the release runs: an exact version and a real date), and runs
   `twine check --strict` on the built distributions, so every pull request
   already passes the checks the release will run.
2. Merge to `main`, then tag the merge commit and push the tag:
   `git tag vX.Y.Z && git push origin vX.Y.Z`. If the date in the changelog
   is not the tag date, fix it first.
3. The `Release` workflow checks that the tag, the version and the changelog
   agree, builds the sdist and the prebuilt wheels with the compiled solver
   (cibuildwheel, configured in `pyproject.toml`), checks every wheel's
   compiled search against the Python one, and creates the GitHub release
   with the sdist and wheels attached and the changelog section as notes.

Publishing to PyPI is off. To turn it on: add a pending trusted publisher on
PyPI (project `pefforza`, owner `tzii`, repository `Pefforza_4`, workflow
`release.yml`, environment `pypi`), then set the repository variable
`PYPI_PUBLISH` to `true` (Settings > Secrets and variables > Actions >
Variables). The `publish` job then uploads every release through Trusted
Publishing, once a maintainer approves the `pypi` environment (Settings >
Environments, required reviewer). Uploaded files are permanent: a version
number can never be uploaded twice.

## Reporting issues

Open a GitHub issue with:

- what you expected
- what happened (logs / stack trace help)
- OS, Python version, and how you installed dependencies
