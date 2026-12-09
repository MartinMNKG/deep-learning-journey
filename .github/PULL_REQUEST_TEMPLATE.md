## What

<!-- One or two sentences: what this PR adds or changes. -->

## Why

<!-- Link the issue: Closes #… -->

## Results

<!-- Metrics vs the success criterion of the exercise (table or numbers), plots if relevant. -->

| Metric | Target | Obtained |
|--------|--------|----------|
|        |        |          |

## Checklist

- [ ] `DLJ_STRICT=1 uv run pytest exercises/NN_name` passes (strict mode: no `not started` left)
- [ ] `uv run ruff check . && uv run ruff format --check .` clean
- [ ] `REPORT.md` filled in
- [ ] History cleaned up (`git rebase -i`) and Conventional Commit messages
- [ ] README progress table updated
