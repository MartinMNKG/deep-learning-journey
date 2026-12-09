# Deep Learning Journey — Module 0 + Module 1 scaffolding — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the scaffolding (package, CI, data loaders, exercise statements, skeletons, tests, git-dojo) for Module 0 (setup) and Module 1 (exercises 01–04, NumPy from scratch), so that Martin can write every solution himself.

**Architecture:** One repo at `/home/martinmnk/Bureau/WORK_AI_1` containing an installable package `dlj` (`src/dlj/`) and an `exercises/` tree. Skeleton functions raise `NotImplementedError`; a root `conftest.py` turns that into a skip so CI stays green until an exercise is started. A separate local repo `/home/martinmnk/Bureau/git-dojo/` holds scripted broken-repo scenarios.

**Tech Stack:** Python 3.12 via uv, NumPy, scikit-learn (datasets only), PyTorch CPU (test reference only in Module 1), pytest, ruff, pre-commit, GitHub Actions, bash.

**Spec:** `docs/superpowers/specs/2026-12-09-deep-learning-journey-design.md` (read §5.2 rows 01–04, §5.3 rows Module 0–04, §5.4, §5.5).

## Global Constraints

- **Never run `git commit`, `git init`, `git add` or create branches in the public repo.** Martin makes every commit (spec §5.5). Each task ends with a *suggested* commit message that goes into `exercises/00_setup/COMMIT_GUIDE.md`, not a commit. The git-dojo setup scripts may run git inside the temporary repos they create.
- **No solution code in the repo.** Every function Martin must write has a signature, a docstring (FR or EN) and `raise NotImplementedError("<exercise id>: <function name>")`. Tests check properties, shapes, finite-difference gradients, or agreement with PyTorch/sklearn. They never contain the analytic formula of what is being learned.
- To validate tests, the implementer writes **reference solutions only in the scratchpad** (`/tmp/claude-1000/s/000720577338/scratchpad/ref/`), runs the tests against them by copying them over the skeletons temporarily, then **restores the skeletons**. Final state: `git diff`-equivalent check that every skeleton still raises `NotImplementedError`.
- Python 3.12 (`uv python pin 3.12`). CI matrix: 3.12 and 3.13. PyTorch CPU-only in CI (`--index-url https://download.pytorch.org/whl/cpu`).
- Code, identifiers, root README, commit messages: English. Exercise statements (`exercises/*/README.md`) and interview sheets: French.
- `data/` is git-ignored. Downloads are cached in `data/` and run only in tests marked `slow`. CI runs `pytest -m "not slow"`.
- Thresholds from the spec are **provisional**. Each statement says so in one line.
- Success thresholds (verbatim from spec): 01: 100 % on setosa vs versicolor. 02: ≥ 95 % test, gradient check < 1e-6. 03: gradients = PyTorch within 1e-6; moons ≥ 97 %. 04: ≥ 97 % MNIST test.

## Review Focus

1. **A half-finished exercise is silently skipped.** If `fit` is done but calls an unimplemented helper, the test skips, and Martin may think it passed. Expected: the skip reason names the exercise id and the missing function, and `pytest -rs` shows it. (Test: Task 1, `test_skip_reason_names_function`.)
2. **Large logits overflow.** `sigmoid(±1000)` and softmax-CE with logits around 1e3 must stay finite and NaN-free. Tests feed these values. (Tasks 3 and 5.)
3. **Broadcasting in autograd.** For `a(3,4) + b(4,)`, `b.grad.shape == (4,)`. The test compares against torch. (Task 4.)
4. **Interrupted or repeated downloads.** A second call loads from the `data/` cache with no network access, and a partial file is never treated as valid (write to `*.part`, then rename). (Task 2.)
5. **A test leaks the solution.** A reviewer reads every test file for closed-form expressions of what Martin must derive. Any such line is a defect. (All exercise tasks: reviewer checklist item.)

---

### Task 1: Repo foundation (package, tooling, CI, skip hook, Module 0 statement)

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.gitignore`, `.pre-commit-config.yaml`, `conftest.py`, `src/dlj/__init__.py` (`__version__ = "0.0.0"`), `src/dlj/numpy_nn/__init__.py`
- Create: `.github/workflows/ci.yml`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/exercise.md`, `CHANGELOG.md` (Keep a Changelog, `## [Unreleased]`), `README.md`, `LICENSE` (MIT, holder "MartinMNKG", Martin can change it)
- Create: `exercises/00_setup/README.md` (FR), `exercises/00_setup/COMMIT_GUIDE.md`
- Test: `tests/test_conftest_skip.py`

**Interfaces:**
- Produces: the pytest behavior: `NotImplementedError` raised during the test call phase → outcome `skipped`, reason `"not started: <exception message>"`. The `slow` marker is registered. `uv sync --extra dev` installs `dlj` editable with numpy, scikit-learn, matplotlib, torch, pytest, ruff, pre-commit.

- [ ] **Step 1: Write failing tests** with `pytester` (enable `pytest_plugins = ["pytester"]` in the test file):
  - `test_not_implemented_is_skipped`: a test module calling a function that raises `NotImplementedError("ex01: fit")` → `result.assert_outcomes(skipped=1)`.
  - `test_skip_reason_names_function`: `-rs` output contains `not started: ex01: fit`.
  - `test_other_errors_still_fail`: raising `ValueError` → `failed=1`.
  - `test_assertion_failure_still_fails`: `assert 1 == 2` → `failed=1`.
- [ ] **Step 2:** Run `uv run pytest tests/test_conftest_skip.py -v`. Expected: FAIL (no hook yet).
- [ ] **Step 3:** Implement the `pytest_runtest_makereport` hookwrapper in the root `conftest.py`: when `call.when == "call"` and `call.excinfo.errisinstance(NotImplementedError)`, set the report outcome to `skipped` with the reason above. Register the `slow` marker in `pyproject.toml` (`[tool.pytest.ini_options]`, `testpaths = ["tests", "exercises"]`, `addopts = "-rs"`). The pytester tests need the hook loaded in the inner run. Have them write a `conftest.py` that does `from conftest import *`, or copy the hook source.
- [ ] **Step 4:** Run `uv run pytest -v`. Expected: 4 passed.
- [ ] **Step 5: Tooling.**
  - `ruff` config: line-length 100, rules `E,F,I,UP,B,NPY`.
  - `.pre-commit-config.yaml`: ruff, ruff-format, end-of-file-fixer, trailing-whitespace, check-added-large-files (`--maxkb=500`).
  - `.gitignore`: Python, `.venv/`, `data/`, `runs/`, `*.pt`, `*.ckpt`, `.ipynb_checkpoints/`, `.idea/`, `.vscode/`.
  - CI: on push to `main` and on pull_request; matrix 3.12/3.13; `astral-sh/setup-uv`; torch CPU index; steps `ruff check`, `ruff format --check`, `pytest -m "not slow"`.
  - Run `uv run ruff check . && uv run ruff format --check .`. Expected: clean.
- [ ] **Step 6: Docs.**
  - `README.md` (EN): one-paragraph pitch, CI badge placeholder (`OWNER/deep-learning-journey`), "Roadmap & progress" table with all 16 exercises from spec §5.2 (columns `# | Exercise | Dataset | Status | Result`, status `⬜ todo`), an "How to run" section (`uv sync --extra dev`, `uv run pytest`), and a "How this repo is built" note: exercise scaffolding generated with an AI assistant, all solutions written by the author.
  - `exercises/00_setup/README.md` (FR), checklist for Martin: create the GitHub repo `deep-learning-journey` (web UI, `gh` is not installed), `git init -b main`, first commit, `git remote add`, `git push -u`, `pre-commit install`, protect `main` (require PR + green CI, linear history), enable squash/rebase merge only, the branch-naming rule `ex/NN-name`, Conventional Commits with examples, the PR template.
  - `COMMIT_GUIDE.md`: one suggested commit per task of this plan (e.g. `chore: bootstrap package, tooling and CI`).
- [ ] **Step 7: Suggested commit (Martin):** `chore: bootstrap dlj package, tooling and CI`

### Task 2: Dataset loaders `dlj.data`

**Files:**
- Create: `src/dlj/data/__init__.py`, `src/dlj/data/_cache.py`, `src/dlj/data/tabular.py`, `src/dlj/data/synthetic.py`, `src/dlj/data/mnist.py`
- Test: `tests/data/test_tabular.py`, `tests/data/test_synthetic.py`, `tests/data/test_mnist.py`

**Interfaces (all return NumPy arrays, `X` float64, `y` int64, split with a fixed `seed`):**
- `data_dir() -> Path`: env `DLJ_DATA_DIR`, else `<repo>/data`.
- `load_iris_binary(seed: int = 0, test_size: float = 0.3) -> tuple[X_train, X_test, y_train, y_test]`: setosa vs versicolor only, labels in {-1, +1}.
- `load_breast_cancer(seed: int = 0, test_size: float = 0.2) -> tuple[...]`: labels {0, 1}, not standardized (Martin does it).
- `make_moons_split(n_samples: int = 1000, noise: float = 0.2, seed: int = 0, test_size: float = 0.2) -> tuple[...]`, `make_xor(n_samples: int = 400, seed: int = 0) -> tuple[X, y]`
- `load_mnist(flatten: bool = True, normalize: bool = True) -> tuple[X_train, X_test, y_train, y_test]`: OpenML `mnist_784` via `sklearn.datasets.fetch_openml(as_frame=False, data_home=data_dir())`, standard split 60000/10000, pixels in [0,1] if normalize. Cache a compressed `.npz` in `data/mnist.npz`, written to `mnist.npz.part` then renamed.

- [ ] **Step 1: Write failing tests.**
  - Iris: shapes sum to 100 rows, 4 features, `set(y) == {-1, 1}`, same seed → identical arrays, different seed → different order.
  - Breast cancer: 569 rows total, 30 features, labels {0, 1}.
  - Moons and XOR: shapes, labels {0, 1}, determinism.
  - MNIST, `@pytest.mark.slow`: shapes `(60000, 784)`/`(10000, 784)`, value range, 10 classes, and a second call with `monkeypatch` making `fetch_openml` raise still works (cache hit).
  - Non-slow: `test_part_file_not_used_as_cache`. A stray `mnist.npz.part` in a tmp `DLJ_DATA_DIR` and a mocked fetch returning a tiny array → the loader fetches instead of loading `.part`.
- [ ] **Step 2:** Run `uv run pytest tests/data -v -m "not slow"`. Expected: FAIL (import errors).
- [ ] **Step 3:** Implement the loaders (this is infrastructure, not an exercise, so the full code is fine). Use `sklearn.model_selection.train_test_split(stratify=y, random_state=seed)`.
- [ ] **Step 4:** Run `uv run pytest tests/data -v`, slow tests included, once locally. Expected: all pass. The MNIST download takes about 1 minute.
- [ ] **Step 5: Suggested commit:** `feat(data): add cached loaders for iris, breast cancer, moons, xor, mnist`

### Task 3: Exercise 01 — Perceptron (Iris)

**Files:**
- Create: `exercises/01_perceptron/README.md` (FR statement), `exercises/01_perceptron/perceptron.py` (skeleton), `exercises/01_perceptron/REPORT.md` (template), `exercises/01_perceptron/tests/test_perceptron.py`

**Interfaces (skeleton Martin fills):**
- `class Perceptron:`, `__init__(self, lr: float = 1.0, n_epochs: int = 100, seed: int = 0)`, `fit(self, X: np.ndarray, y: np.ndarray) -> "Perceptron"` (y ∈ {-1,+1}; stores `self.w_: (d,)`, `self.b_: float`, `self.n_updates_: list[int]` per epoch; stops early on an epoch with 0 updates), `decision_function(self, X) -> np.ndarray (n,)`, `predict(self, X) -> np.ndarray` in {-1,+1}.
- `plot_decision_boundary(model, X, y, ax=None)`: provided, matplotlib, not an exercise. Implement it fully.

- [ ] **Step 1: Write tests.**
  - `test_separable_toy`: 2-D points `[[2,2],[3,3],[-2,-2],[-3,-1]]` with labels `[1,1,-1,-1]` → `predict == y`.
  - `test_converges`: `n_updates_[-1] == 0` on separable data.
  - `test_iris_setosa_vs_versicolor`: `load_iris_binary()` → test accuracy == 1.0.
  - `test_predict_values`: output ⊂ {-1, 1}.
  - `test_shapes`: `w_.shape == (4,)`.
- [ ] **Step 2:** Run `uv run pytest exercises/01_perceptron -v`. Expected: 5 skipped with reason `not started: ex01: ...`.
- [ ] **Step 3:** Write the reference solution in the scratchpad, copy it over, run the tests (expect 5 passed), then restore the skeleton and rerun (expect 5 skipped).
- [ ] **Step 4: Statement `README.md` (FR).** Sections:
  - Objectif.
  - Notions (règle de mise à jour à découvrir, théorème de convergence de Novikoff à lire).
  - Dataset et source (UCI Iris, lien).
  - Ce que tu codes.
  - Critère de réussite (provisoire).
  - Commande de test.
  - **Pratique git** : branche `ex/01-perceptron`, commits atomiques avec `git add -p`, ouvrir une PR avec le template.
  - « Pour aller plus loin » : que se passe-t-il sur versicolor vs virginica ?

  `REPORT.md` template headings: Résultats, Courbes, Ce que j'ai appris, Questions ouvertes.
- [ ] **Step 5: Suggested commit:** `feat(ex01): scaffold perceptron exercise`

### Task 4: Exercise 02 — Logistic regression + gradient check (Breast Cancer)

**Files:**
- Create: `src/dlj/numpy_nn/gradcheck.py` (skeleton), `exercises/02_logistic_regression/{README.md, logreg.py, REPORT.md}`, `exercises/02_logistic_regression/tests/test_logreg.py`, `tests/numpy_nn/test_gradcheck.py`

**Interfaces (skeletons):**
- `dlj.numpy_nn.gradcheck.numerical_gradient(f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6) -> np.ndarray`: central differences, same shape as `x`, must not leave `x` modified. `relative_error(a: np.ndarray, b: np.ndarray) -> float`: max relative error, safe at zero.
- `logreg.py`: `sigmoid(z) -> np.ndarray` (stable), `bce_loss(y, p, eps=1e-12) -> float` (mean), `bce_grad(X, y, w, b) -> tuple[np.ndarray, float]`, `class Standardizer` with `fit(X) -> Standardizer`, `transform(X) -> np.ndarray` (zero-variance columns must not divide by 0), `train(X, y, lr=0.1, n_epochs=500) -> tuple[w, b, list[float]]`, `predict_proba(X, w, b)`, `predict(X, w, b, threshold=0.5)`.

- [ ] **Step 1: Write tests.**
  - Gradcheck: on `f(x)=sum(x**3)` the result is close to `3x**2` (a test of the tool, not of the exercise); `x` is unchanged after the call; `relative_error(z, z) == 0` for zeros.
  - Logreg:
    - `sigmoid([-1000, 0, 1000])` is finite, equals `[0, .5, 1]` within 1e-12, and emits no RuntimeWarning (`np.errstate(all="raise")`).
    - `bce_loss` is finite when p ∈ {0, 1}.
    - `bce_grad` matches a finite-difference gradient computed **inside the test** with its own central difference on random data: relative error < 1e-6.
    - `Standardizer` gives mean 0 / std 1 on train and handles a constant column.
    - Loss history is non-increasing over the first 50 epochs (lr 0.1, standardized).
    - Breast cancer test accuracy ≥ 0.95.
- [ ] **Step 2:** Run the tests. Expected: all skipped, except the gradcheck test that probes the tool, which also skips (it calls a skeleton).
- [ ] **Step 3:** Validate with the scratchpad reference (all pass), then restore the skeletons (all skip).
- [ ] **Step 4: Statement (FR).**
  - Derive the BCE gradient on paper first, and include a photo or LaTeX of the derivation in REPORT.
  - Why the stable sigmoid.
  - Source: UCI Breast Cancer Wisconsin (Diagnostic).
  - **Pratique git** : `git rebase -i` to squash/reword before the PR, `git commit --fixup <sha>` + `git rebase -i --autosquash main`.
- [ ] **Step 5: Suggested commit:** `feat(ex02): scaffold logistic regression and gradcheck exercise`

### Task 5: Exercise 03 — Mini autograd (moons, XOR)

**Files:**
- Create: `src/dlj/numpy_nn/autograd.py` (skeleton), `exercises/03_autograd/{README.md, train_moons.py, REPORT.md}`, `tests/numpy_nn/test_autograd.py`, `exercises/03_autograd/tests/test_moons.py`

**Interfaces (skeleton):** `class Tensor:`
- `__init__(self, data, requires_grad: bool = False, _parents: tuple = (), _op: str = "")`; attributes `data: np.ndarray (float64)`, `grad: np.ndarray | None`.
- Ops returning `Tensor`: `__add__`, `__radd__`, `__sub__`, `__rsub__`, `__mul__`, `__rmul__`, `__truediv__`, `__neg__`, `__pow__(float)`, `__matmul__`, `sum(axis=None, keepdims=False)`, `mean(axis=None, keepdims=False)`, `relu()`, `tanh()`, `exp()`, `log()`, `sigmoid()`, `reshape(*shape)`, `T` (property).
- `backward(self, grad: np.ndarray | None = None) -> None`: topological order; seed is ones for a scalar, otherwise `grad` is required; gradients accumulate.
- `zero_grad(self) -> None`.
- Helper to implement: `_unbroadcast(grad: np.ndarray, shape: tuple) -> np.ndarray`.

`train_moons.py`: `build_mlp(sizes: list[int], seed: int = 0) -> list[Tensor]` (params), `forward(params, X: Tensor) -> Tensor` (logits), `train(X, y, sizes=[2,16,16,1], lr=0.1, n_epochs=500, seed=0) -> tuple[params, list[float]]`, `accuracy(params, X, y) -> float`.

- [ ] **Step 1: Write tests.**
  - Parametrized over every op: same random inputs in `Tensor` and `torch.tensor(..., dtype=float64, requires_grad=True)`, apply `op(...).sum().backward()`, then forward values and every input's `.grad` must match within `atol=1e-6`.
  - Separate tests:
    - Broadcasting `(3,4)+(4,)` and `(3,4)*(3,1)` (the grad shapes match the inputs).
    - Reuse of a node (`y = x*x + x`) accumulates correctly.
    - A diamond graph (`a→b, a→c, b+c`).
    - Calling `backward()` on a non-scalar without `grad` raises `ValueError`.
    - `log`/`exp` and `relu` at 0 follow torch's convention (grad 0).
  - Moons: test accuracy ≥ 0.97 (not slow, < 30 s CPU). XOR with `[2,8,1]` reaches 100 %.
- [ ] **Step 2:** Run. Expected: all skipped.
- [ ] **Step 3:** Validate with the scratchpad reference, then restore. Check that the moons test runs in < 30 s.
- [ ] **Step 4: Statement (FR).**
  - Notions: computation graph, chain rule, topological order, why accumulate.
  - Code scalar → tensor in steps: suggested op order (add, mul, then broadcasting, then matmul).
  - **Pratique git** : open a GitHub issue "ex03 autograd", link it to the PR with `Closes #n`, review your own diff in the GitHub UI before merging.
- [ ] **Step 5: Suggested commit:** `feat(ex03): scaffold autograd engine exercise`

### Task 6: Exercise 04 — NumPy MLP with optimizers (MNIST) + release v0.1

**Files:**
- Create: `src/dlj/numpy_nn/layers.py`, `src/dlj/numpy_nn/losses.py`, `src/dlj/numpy_nn/optim.py` (skeletons), `exercises/04_mlp_mnist/{README.md, train.py, REPORT.md}`, `tests/numpy_nn/test_layers.py`, `tests/numpy_nn/test_optim.py`, `exercises/04_mlp_mnist/tests/test_mnist.py`

**Interfaces (skeletons; explicit forward/backward layers, no autograd, on purpose):**
- `class Module`: `forward(x) -> np.ndarray`, `backward(grad_out) -> np.ndarray` (returns grad wrt input, fills param grads), `params() -> list[Parameter]`; `train()`/`eval()` flags.
- `@dataclass class Parameter: value: np.ndarray; grad: np.ndarray`.
- `Linear(in_features: int, out_features: int, init: str = "he", seed: int = 0)` with weight `(in, out)` and bias `(out,)`; `ReLU()`; `Sequential(*modules)`.
- `losses.SoftmaxCrossEntropy`: `forward(logits (n,k), y int (n,)) -> float` (mean, stable), `backward() -> np.ndarray (n,k)`.
- `optim.SGD(params, lr: float, momentum: float = 0.0)`, `optim.Adam(params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8)`; both have `step()` and `zero_grad()`.
- `train.py`: `train(hidden=(256, 128), optimizer="adam", lr=1e-3, batch_size=128, n_epochs=10, seed=0) -> dict` with keys `train_loss`, `test_acc` (lists per epoch).

- [ ] **Step 1: Write tests.**
  - Layers vs torch (float64): `Linear` forward/backward (input grad, weight grad, bias grad) matches `torch.nn.functional.linear` with transposed weights within 1e-6; `ReLU` matches; `Sequential` chains backward.
  - `SoftmaxCrossEntropy`: matches `torch.nn.functional.cross_entropy` (value + grad), and is finite with logits `[[1000, 0, -1000]]`.
  - He init: the std of the weights for `Linear(1000, 1000)` is within 5 % of `sqrt(2/1000)`.
  - Optimizers: 5 steps of SGD with momentum 0.9 and of Adam on a fixed quadratic match `torch.optim.SGD`/`torch.optim.Adam` parameter trajectories within 1e-8; `zero_grad` zeroes.
  - MNIST, `@pytest.mark.slow`: `train()` → final `test_acc ≥ 0.97`.
  - Non-slow smoke test: 1 epoch on the first 2000 training samples (monkeypatch the loader), and the loss decreases.
- [ ] **Step 2:** Run. Expected: all skipped.
- [ ] **Step 3:** Validate with the scratchpad reference (including the slow MNIST test once, < 5 min CPU), then restore.
- [ ] **Step 4: Statement (FR).**
  - Notions: vectorized backprop, the softmax+CE gradient, He init, momentum, Adam with bias correction.
  - Ablation to put in REPORT: SGD vs momentum vs Adam curves.
  - Source: MNIST via OpenML.
  - **Pratique git — release v0.1**:
    - bump `dlj.__version__` to `0.1.0`;
    - update `CHANGELOG.md` (`## [0.1.0]`);
    - `git tag -a v0.1.0 -m "Module 1: NumPy from scratch"`, `git push --tags`;
    - create a GitHub Release from the tag;
    - update the README progress table.
- [ ] **Step 5: Suggested commit:** `feat(ex04): scaffold numpy MLP, losses and optimizers exercise`

### Task 7: git-dojo (3 scenarios) + Module 1 interview sheet

**Files:**
- Create (outside the public repo): `/home/martinmnk/Bureau/git-dojo/README.md` (FR), `lib.sh` (helpers: `new_repo <dir>`, `fake_commit <msg>`), `scenarios/01_lost_commit/{README.md,setup.sh,check.sh}`, `scenarios/02_bad_rebase/...`, `scenarios/03_detached_head/...`, `tests/run_all.sh`
- Create (public repo): `docs/interview/module_1.md` (FR)

**Interfaces:**
- `setup.sh [workdir]` creates `workdir/repo` (default `./playground`) in the broken state and prints the mission. `check.sh [workdir]` exits 0 with `✅` if fixed, else non-zero with a hint.
- Scenario 01: three commits, then `git reset --hard HEAD~2`. Mission: recover commit "feature C" onto `main` (use the reflog). The check verifies that `main`'s log contains the 3 commit messages and the working tree is clean.
- Scenario 02: a feature branch rebased onto `main` with a conflict resolved badly (one file loses lines). Mission: restore the pre-rebase state (`ORIG_HEAD` / reflog). The check compares file content against the original hash saved by setup in `.dojo/expected`.
- Scenario 03: HEAD is detached and 2 commits were made on it, then `git checkout main`. Mission: put those commits on a new branch `rescue`. The check verifies that `rescue` contains both messages.

- [ ] **Step 1:** Write `tests/run_all.sh`. For each scenario, in a `mktemp -d`: run setup, assert check fails, apply the known fix (a hard-coded solution **in the test script only**, which is acceptable here because the dojo is not public), assert check passes.
- [ ] **Step 2:** Run `bash /home/martinmnk/Bureau/git-dojo/tests/run_all.sh`. Expected: FAIL (scripts missing).
- [ ] **Step 3:** Write `lib.sh` and the 3 scenarios. Use `set -euo pipefail` and pass `-c user.name=dojo -c user.email=dojo@example.invalid` to git so the scripts never depend on or modify the user's git config.
- [ ] **Step 4:** Run `run_all.sh`. Expected: `3/3 scenarios OK`.
- [ ] **Step 5: Interview sheet** `docs/interview/module_1.md` (FR): 12 questions, no answers, with an empty `**Ma réponse :**` space under each:
  - perceptron convergence and its limits (XOR);
  - why BCE and not MSE for classification;
  - numerical stability of softmax;
  - the cost of forward vs reverse mode autodiff;
  - why accumulate gradients;
  - vanishing gradients with sigmoid;
  - He vs Xavier;
  - momentum's intuition;
  - Adam's bias correction;
  - batch size and generalization;
  - gradient checking pitfalls (eps, kinks);
  - vectorized complexity of an MLP forward pass.
- [ ] **Step 6: Suggested commit (public repo):** `docs: add module 1 interview sheet`

### Task 8: Final verification

- [ ] Run `uv run ruff check . && uv run ruff format --check .`. Expected: clean.
- [ ] Run `uv run pytest -m "not slow"`. Expected: 0 failed. Only the infrastructure tests pass (conftest + data); every exercise test is `skipped` with a `not started:` reason.
- [ ] `grep -rn "NotImplementedError" src/dlj/numpy_nn exercises/*/` lists every skeleton function. A script also confirms that no skeleton body contains anything other than docstring + raise.
- [ ] Confirm the scratchpad `ref/` content was never copied into the repo (`grep` for a sentinel comment `# REF-SOLUTION` placed at the top of each reference file → 0 hits in the repo).
- [ ] Confirm that no `.git` directory exists in `WORK_AI_1` (Martin initializes it).
- [ ] Run `bash /home/martinmnk/Bureau/git-dojo/tests/run_all.sh`. Expected: `3/3`.
