# Commits suggérés pour le scaffolding

Le scaffolding a été écrit sans aucun commit : c'est à toi de construire l'historique.
Suggestion de découpage (un commit par ligne, dans cet ordre). Adapte si tu veux, mais garde
des commits **atomiques** : chacun doit laisser le dépôt dans un état cohérent.

| # | Fichiers | Message |
|---|----------|---------|
| 1 | `pyproject.toml .python-version .gitignore uv.lock LICENSE README.md src/dlj/__init__.py src/dlj/numpy_nn/__init__.py` | `chore: bootstrap dlj package` |
| 2 | `conftest.py tests/test_conftest_skip.py` | `test: report unimplemented exercises as skipped` |
| 3 | `.pre-commit-config.yaml .github/` | `ci: add lint and test workflow, PR and issue templates` |
| 4 | `CHANGELOG.md exercises/00_setup/ docs/superpowers/` | `docs: add changelog, setup guide and design documents` |
| 5 | `src/dlj/data/ tests/data/` | `feat(data): add cached loaders for iris, breast cancer, moons, xor, mnist` |
| 6 | `exercises/conftest.py exercises/01_perceptron/` | `feat(ex01): scaffold perceptron exercise` |
| 7 | `src/dlj/numpy_nn/gradcheck.py tests/numpy_nn/test_gradcheck.py exercises/02_logistic_regression/` | `feat(ex02): scaffold logistic regression and gradcheck exercise` |
| 8 | `src/dlj/numpy_nn/autograd.py tests/numpy_nn/test_autograd.py exercises/03_autograd/` | `feat(ex03): scaffold autograd engine exercise` |
| 9 | `src/dlj/numpy_nn/{layers,losses,optim}.py tests/numpy_nn/test_{layers,optim}.py exercises/04_mlp_mnist/` | `feat(ex04): scaffold numpy MLP, losses and optimizers exercise` |
| 10 | `docs/interview/` | `docs: add module 1 interview sheet` |

`README.md` est dans le commit 1 car `pyproject.toml` le déclare comme `readme` : sans lui, le
package ne s'installe pas, et chaque commit doit rester installable.

Astuce : `git add -p` pour ne prendre qu'une partie d'un fichier, `git commit --amend` pour
corriger le dernier commit **avant** de pousser, `git log --stat` pour relire.
