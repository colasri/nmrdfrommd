# NMRDfromMD - Developer section

## How to contribute

If you intend to make modifications to the code, please raise an
issue or send an email first. Then fork the repository, apply
your changes, and submit a pull request for review.

## Development install

The project is managed with [uv](https://docs.astral.sh/uv/), which
needs to be installed first. NMRDfromMD requires Python 3.12 or newer;
uv downloads a suitable Python if none is installed. From the
repository root:

```bash
uv sync
```

This creates a local virtual environment in `.venv/`, with the package
installed in editable mode and the `test` and `lint` dependency groups
(defined in `pyproject.toml`, and never installed for end users). The
versions are those locked in `uv.lock`, so everyone gets the same
environment.

Run any command in this environment with `uv run`, which also keeps it
in sync with `uv.lock`, for example `uv run python my_script.py`.
Alternatively, activate it with `source .venv/bin/activate`.

### Changing dependencies

Add or remove dependencies with `uv add` and `uv remove` (with
`--group test` or `--group lint` for development tools); they update
`pyproject.toml` and `uv.lock` together. Commit both files. To update
the locked versions to the newest releases allowed by `pyproject.toml`:

```bash
uv lock --upgrade
```

## Running the tests

From the repository root:

```bash
uv run pytest
```

With a coverage report (written to the terminal and to `htmlcov/`):

```bash
uv run pytest --cov --cov-report=term-missing --cov-report=html
```

### Tests that guard the results

Three groups of tests make sure that a change to the implementation
(for example an optimisation) does not change the results:

- `tests/test_reference_implementation.py` compares the correlation
  function with a naive, independent implementation, on small synthetic
  systems (`tests/synthetic.py`);
- `tests/test_invariance.py` checks that the results do not depend on
  the order of the atoms, a translation, or periodic images;
- `tests/test_snapshot.py` compares every result of `run_analysis()`
  with reference values saved in `tests/snapshots/`.

When a change is meant to modify the results (a physics fix, for
example), regenerate the snapshots on purpose, review the change, and
commit them with it:

```bash
uv run pytest tests/test_snapshot.py --update-snapshots
```

## Benchmark

`benchmarks/bench.py` measures the run time and peak memory of `NMRD`
on synthetic water-like systems, varying one parameter at a time
(target atoms, neighbours, frames, analysis options). It takes about a
minute; the trajectory files are written once to `benchmarks/.cache/`.

```bash
uv run python benchmarks/bench.py --output before.json   # on the reference branch
uv run python benchmarks/bench.py --compare before.json  # after a change
```

Run both on the same machine, with nothing else running. CI only runs
`--quick`, to check that the script works.

## Linting and type checking

```bash
uv run ruff check .   # add --fix to apply the automatic fixes
uv run ruff format .  # reformat the code
uv run ty check
```

These checks run in CI on every push and pull request, and a finding
fails the workflow. The versions of ruff and ty are pinned in
`pyproject.toml`, because new releases can add rules; update them on
purpose, and fix any new findings in the same change.

## Continuous integration

The GitHub Actions workflow (`.github/workflows/python-app.yml`) runs on
every push and pull request to `main`, and can also be started by hand
from the Actions tab ("Run workflow"). It runs:

- the test suite on Python 3.12 and on the newest stable Python, with the
  newest releases of the dependencies (not the versions in `uv.lock`, so
  that a new release that breaks the package is noticed), and uploads
  the coverage reports
  (`coverage.xml` and `htmlcov/`) as artifacts named
  `coverage-py<version>-<dependencies>`. Failures on the newest Python
  are shown, but do not fail the workflow, because dependencies may lack
  wheels for it right after a Python release;
- the test suite on Python 3.12 with the oldest versions allowed by the
  lower bounds in `pyproject.toml` (`uv sync --resolution
  lowest-direct`). Every direct dependency, including those of the
  `test` group, therefore needs a lower bound;
- a check that `uv.lock` is up to date with `pyproject.toml`, then ruff
  and ty, with the locked versions;
- a build of the sdist and wheel, checked with `twine check`, and
  uploaded as an artifact named `dist`.

Dependabot (`.github/dependabot.yml`) opens monthly pull requests to
update the GitHub Actions used by the workflow, and the versions locked
in `uv.lock`.

## Releasing a new version

Releases are meant to be published to PyPI by the `publish` job of the
workflow, using PyPI trusted publishing (no token is stored in the
repository):

1. Update `version` in `pyproject.toml`, and merge that change into
   `main`.
2. Tag the merge commit and push the tag:

   ```bash
   git tag v0.3.0
   git push origin v0.3.0
   ```

3. The workflow builds the package and, once the tests pass, uploads it
   to PyPI.

Note: the `publish` job does not run yet. The workflow is not triggered
by tags, and the job's configuration needs updating (see `REVIEW.md`).
Until then, a release can be built and checked locally with:

```bash
uv build
uvx twine check dist/*
```
