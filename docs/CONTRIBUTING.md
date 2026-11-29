# Contributing Guide

## Clone and configure

```bash
git clone https://github.com/FarisMujacic/youtube-trending-prediction.git
cd youtube-trending-prediction
python -m venv .venv
```

Activate `.venv` (`.\.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux), then run:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[notebook,test]"
python -m pytest
```

Follow the kernel setup in [the README](../README.md#environment-setup) and obtain local data using [the acquisition guide](../data/README.md).

## Issues and branches

Use a GitHub Issue for a specific, reviewable outcome with completion criteria and relevant methodology links. Pull the latest `main`, then create a branch:

```bash
git switch main
git pull --ff-only
git switch -c feature/short-description
```

Recommended names include:

- `feature/data-understanding`
- `feature/eda`
- `feature/target-construction`
- `feature/feature-engineering`
- `feature/model-development`
- `feature/evaluation`
- `docs/project-report`

No branch is assigned to a particular member. Keep one coherent concern per branch and avoid long-lived branches where possible.

## Making changes

- Read `README.md`, `AGENTS.md`, and the relevant methodology/data documentation first.
- Put reusable transformations in `src/` with tests; use notebooks for analysis narratives and calls to shared logic.
- Never silently change the target, split, feature allowlists, primary metrics, or exclusion criteria. Add an accepted `DECISIONS.md` entry.
- Log every formal experiment in `EXPERIMENT_LOG.md`, including unsuccessful runs.
- Update the data dictionary and methodology when interfaces or definitions change.
- Do not commit raw/derived datasets, credentials, virtual environments, notebook checkpoints, or large models.

Before opening a pull request:

```bash
python -m pytest
git status --short
```

Run any affected notebook top-to-bottom, ensure it has no fabricated/stale results, and clear bulky or sensitive outputs. Include concise English Markdown explanations and TODOs for incomplete work.

## Avoiding notebook merge conflicts

Coordinate ownership of a notebook in its Issue/PR. Avoid simultaneous edits to the same `.ipynb`; reusable code changes should happen in `src/`. Pull/rebase before editing, keep cells focused, do not reorder unrelated cells, and avoid committing voluminous output. If a conflict occurs, resolve it by agreeing which logical cell changes to retain—not by blindly accepting an entire file.

## Shared-function communication

Before changing a public function name, parameters, returned columns, path, constant, or feature definition:

1. State the proposed interface/effect in the Issue or team channel.
2. Search notebooks/tests for consumers.
3. Update code, tests, documentation, and dependent notebook cells together.
4. Call the change out prominently in the pull request.

## Pull requests

A pull request should include:

- Purpose and linked Issue
- Files/stages affected
- Commands run and verification results
- Data or methodology decisions and corresponding log links
- Expected notebook/output changes
- Known limitations and intentionally unfinished items

Do not mix formatting-only changes with analytical logic unless necessary.

## Reviewing another member's work

Check correctness before style:

- Does it preserve the research question and exact target?
- Are only first-day predictors used, and is learned preprocessing training-only?
- Are chronological split/test-set rules preserved?
- Are tests synthetic and meaningful rather than tailored to current data?
- Can a student explain the method and reproduce the result?
- Are statistics/results generated rather than typed or fabricated?
- Are important choices documented and Git-ignored files still protected?

Run relevant tests/code locally, leave specific comments, distinguish blocking problems from suggestions, and confirm requested changes before approval.

## Keeping `main` stable

Merge reviewed, passing, scoped pull requests only. Prefer small changes, preserve backward compatibility where practical, and do not force-push shared branches. Never commit or push on someone else's behalf without explicit permission. A completed task must have its Issue/PR documentation and relevant checklists updated.

