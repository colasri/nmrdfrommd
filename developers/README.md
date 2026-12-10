# NMRDfromMD - Developer section

## How to contribute

If you intend to make modifications to the code, please raise an
issue or send an email first. Then fork the repository, apply
your changes, and submit a pull request for review.

## Development install

NMRDfromMD requires Python 3.12 or newer. For local development, install
the package in editable mode together with the development tools
(the `--group` option requires pip 25.1 or newer):

```bash
pip install -e . --group test --group lint
```

The `test` and `lint` dependency groups are defined in `pyproject.toml`
and are never installed for end users.

## Running the tests

From the repository root:

```bash
pytest
```

With a coverage report (written to the terminal and to `htmlcov/`):

```bash
pytest --cov --cov-report=term-missing --cov-report=html
```

The editable install matters here: with a regular install, the tests
import the copy in `site-packages` and coverage of `nmrdfrommd/` reads 0%.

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
pytest tests/test_snapshot.py --update-snapshots
```

## Benchmark

`benchmarks/bench.py` measures the run time and peak memory of `NMRD`
on synthetic water-like systems, varying one parameter at a time
(target atoms, neighbours, frames, analysis options). It takes about a
minute; the trajectory files are written once to `benchmarks/.cache/`.

```bash
python benchmarks/bench.py --output before.json   # on the reference branch
python benchmarks/bench.py --compare before.json  # after a change
```

Run both on the same machine, with nothing else running. CI only runs
`--quick`, to check that the script works.

## Linting and type checking

```bash
pip install -e . --group lint --group test  # ty also checks the tests
ruff check .          # add --fix to apply the automatic fixes
ruff format .         # reformat the code
ty check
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
  latest versions of the dependencies, and uploads the coverage reports
  (`coverage.xml` and `htmlcov/`) as artifacts named
  `coverage-py<version>-<dependencies>`. Failures on the newest Python
  are shown, but do not fail the workflow, because dependencies may lack
  wheels for it right after a Python release;
- the test suite on Python 3.12 with the oldest dependency versions
  allowed by `pyproject.toml`. When you change a minimum version in
  `pyproject.toml`, update the `pins` of this job too;
- ruff and ty;
- a build of the sdist and wheel, checked with `twine check`, and
  uploaded as an artifact named `dist`.

Dependabot (`.github/dependabot.yml`) opens a monthly pull request to
update the GitHub Actions used by the workflow.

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
pip install build twine
python -m build
twine check dist/*
```
