# Repository Instructions for Coding Agents

Before changing this repository, read `README.md` and the documentation relevant to the requested stage.

## Research safeguards

- Preserve the approved research question.
- Never silently change the target definition: class 1 means at least five distinct Trending dates during the seven-calendar-day window beginning on the first observed Trending date.
- Never introduce data leakage or use future engagement statistics as model inputs.
- Never use the final test set for feature selection, threshold selection, hyperparameter selection, or any other model-development decision.
- Never fabricate dataset statistics, plots, citations, experimental results, or conclusions.
- Keep the distinction between first *observed* Trending appearance and an unknown first-ever Trending appearance explicit.
- Treat missing collection dates as unknown observation coverage, not as evidence that a video was absent from Trending.

## Implementation expectations

- Prefer simple, interpretable implementations that students can understand and explain.
- Fit learned preprocessing only on training data, preferably inside scikit-learn pipelines.
- Keep explicit feature allowlists for both experiments and exclude identifiers, target-derived fields, and future information.
- Document important methodological changes in `docs/DECISIONS.md` and experiments in `docs/EXPERIMENT_LOG.md`.
- Update relevant documentation when implementing a new project stage.
- Add or update tests for shared logic, especially target construction, features, and temporal splitting.
- Keep changes scoped to the requested task and do not overwrite another contributor's work.

## Collaboration and repository hygiene

- Do not commit raw or generated datasets, secrets, API keys, virtual environments, notebook checkpoints, or large model artifacts.
- Do not automatically commit or push; explicit permission is required.
- Avoid large notebook outputs and unrelated notebook reformatting.
- Communicate changes to shared functions before merging them.
- Leave the main branch stable and reviewable.

