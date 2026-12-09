# Exercice 02 : régression logistique et vérification de gradient

**Module 1 · NumPy from scratch** · durée indicative : 2–3 h

## Objectif

Passer d'un seuil dur (le perceptron) à une **probabilité** : un neurone sigmoïde entraîné par
descente de gradient sur l'entropie croisée binaire (BCE). Et surtout, construire l'outil que tu
réutiliseras partout : la **vérification numérique du gradient**.

## Notions à maîtriser

- Sigmoïde, log-vraisemblance, BCE. Pourquoi la BCE plutôt que la MSE pour classer ?
- **Dérive à la main** `dL/dw` et `dL/db` pour la BCE moyenne de `sigmoid(Xw + b)`. Mets la
  dérivation dans `REPORT.md` (LaTeX ou photo). Le résultat est d'une simplicité étonnante.
- Stabilité numérique : `np.exp(1000)` déborde. Comment écrire une sigmoïde qui ne déborde jamais ?
- Différences finies centrées : pourquoi centrées, quel `eps` choisir, erreur relative.
- Standardisation : pourquoi elle accélère la descente de gradient, et pourquoi on la calcule
  **uniquement** sur le train.

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**,
[UCI ML Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) :
569 tumeurs, 30 caractéristiques calculées sur des images de biopsie, maligne (0) ou bénigne (1).

```python
from dlj.data import load_breast_cancer

X_train, X_test, y_train, y_test = load_breast_cancer()  # non standardisé
```

## Ce que tu codes

1. `src/dlj/numpy_nn/gradcheck.py` : `numerical_gradient`, `relative_error`. Ce module de la
   librairie servira aux exercices 03 et 04.
2. `logreg.py` : `sigmoid`, `bce_loss`, `bce_grad`, `Standardizer`, `train`, `predict_proba`, `predict`.

Utilise ton `numerical_gradient` pour vérifier ton `bce_grad` **avant** de lancer les tests.

## Critère de réussite

- Exactitude test ≥ 95 %.
- Erreur relative entre ton gradient analytique et le gradient numérique < 1e-6.
- Perte d'entraînement décroissante (lr = 0.1, données standardisées).

*(Seuils provisoires.)*

```bash
uv run pytest exercises/02_logistic_regression tests/numpy_nn/test_gradcheck.py -rs
```

Avant de merger, relance la même commande en mode strict (`DLJ_STRICT=1 uv run pytest …`) :
un test encore « not started » y devient un échec.

## Pratique git : nettoyer son historique avant la PR

Travaille « salement » sur `ex/02-logistic-regression` (commits `wip`, oublis), **puis** :

1. `git log --oneline main..HEAD` pour voir le désordre.
2. Pour corriger un ancien commit : `git commit --fixup <sha>` puis
   `git rebase -i --autosquash main`.
3. `git rebase -i main` : utilise `squash`, `fixup` et `reword` pour obtenir 2–4 commits
   propres en Conventional Commits (`feat(ex02): …`, `test(ex02): …`, `docs(ex02): …`).
4. Tu as déjà poussé la branche ? `git push --force-with-lease` (et jamais `--force` tout court :
   explique pourquoi dans ton rapport).

## Pour aller plus loin

- Compare ta solution à `sklearn.linear_model.LogisticRegression` : mêmes poids ?
- Trace la courbe de perte avec et sans standardisation, avec plusieurs `lr`.
- Ajoute une régularisation L2 et vérifie le nouveau gradient avec ton gradcheck.
