# Module 0 : mise en place du dépôt

Objectif : transformer ce dossier en dépôt git public **propre dès le premier commit**, avec les
garde-fous qu'on attend d'un projet d'équipe (CI, branche protégée, PR, hooks).

## 1. Environnement

```bash
uv sync --extra dev
uv run pytest -rs      # tout doit être vert ou "not started"
```

## 2. Initialiser git

```bash
git init -b main
git config user.name  "<ton nom>"       # vérifie aussi `git config --global --list`
git config user.email "<ton email GitHub>"
git status                               # vérifie que data/, .venv/ n'apparaissent pas
```

Lis `.gitignore` et explique-toi pourquoi chaque ligne est là. Pour `uv.lock` : on le versionne
(reproductibilité), même s'il épingle la version CUDA de PyTorch localement.

## 3. Hooks pre-commit

```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

## 4. Premiers commits (en suivant COMMIT_GUIDE.md)

Ne fais **pas** un seul commit géant « initial commit ». Découpe avec `git add <chemins>` en
commits logiques, dans l'ordre du guide. Vérifie chaque commit avec `git show --stat`.

## 5. GitHub

1. Crée le dépôt `deep-learning-journey` sur github.com (public, **sans** README ni licence :
   tu les as déjà). `gh` n'est pas installé : passe par l'interface web, ou installe `gh`.
2. ```bash
   git remote add origin git@github.com:<toi>/deep-learning-journey.git
   git push -u origin main
   ```
3. Remplace `OWNER` dans le badge CI du README (dans une PR, cf. étape 6 !).
4. Settings → Branches → règle sur `main` : PR obligatoire, CI verte obligatoire (job `test`),
   historique linéaire obligatoire.
5. Settings → General → Pull Requests : n'autorise que *squash merge* et *rebase merge*,
   coche « Automatically delete head branches ».

## 6. Première PR : le badge

```bash
git switch -c chore/ci-badge
# remplace OWNER dans README.md
git commit -am "docs: point CI badge to the GitHub repository"
git push -u origin chore/ci-badge
```

Ouvre la PR, regarde la CI tourner, merge-la en *squash*, puis :

```bash
git switch main && git pull --ff-only
git branch -d chore/ci-badge
```

## Règles pour toute la suite

- Une branche par exercice : `ex/01-perceptron`, `ex/02-logistic-regression`, …
- Messages au format [Conventional Commits](https://www.conventionalcommits.org/) en anglais :
  `feat(ex01): implement perceptron update rule`, `test(ex02): …`, `fix: …`, `docs: …`,
  `refactor: …`, `chore: …`. Impératif, ≤ 72 caractères pour la première ligne.
- Jamais de push direct sur `main`. Jamais de données ni de checkpoints commités.
- Avant chaque PR : `git log --oneline main..HEAD` doit raconter une histoire lisible.
- Avant de merger un exercice, lance ses tests en **mode strict** : un test « not started »
  y devient un échec. Exemple : `DLJ_STRICT=1 uv run pytest exercises/01_perceptron`
  (ajoute aussi les tests de `tests/numpy_nn/` qui concernent ce que tu as codé dans `src/dlj/`).
