# Exercice 01 : le perceptron

**Module 1 · NumPy from scratch** · durée indicative : 1–2 h

## Objectif

Coder le plus ancien réseau de neurones : un seul neurone, une fonction seuil, et la règle
d'apprentissage de Rosenblatt. Comprendre *pourquoi* il converge sur des données linéairement
séparables, et pourquoi il échoue sur les autres.

## Notions à maîtriser

- Classifieur linéaire : score `w·x + b`, frontière de décision (un hyperplan).
- La règle de mise à jour du perceptron : retrouve-la (ou dérive-la) toi-même. Indice : on ne
  met à jour que sur une erreur, et dans la direction qui corrige cette erreur.
- Théorème de convergence de Novikoff (1962) : borne sur le nombre de mises à jour en fonction
  de la marge. À lire, puis à expliquer en trois phrases dans `REPORT.md`.

## Dataset

**Iris** (Fisher, 1936), [UCI ML Repository](https://archive.ics.uci.edu/dataset/53/iris).
On garde seulement *setosa* (−1) vs *versicolor* (+1), 4 caractéristiques en cm.

```python
from dlj.data import load_iris_binary

X_train, X_test, y_train, y_test = load_iris_binary()
```

## Ce que tu codes

Dans `perceptron.py` : `Perceptron.fit`, `Perceptron.decision_function`, `Perceptron.predict`.
`plot_decision_boundary` est fourni pour tes figures.

## Critère de réussite

- 100 % d'exactitude sur le test setosa vs versicolor.
- Arrêt anticipé : la dernière époque ne fait aucune mise à jour.

*(Seuil provisoire : si tu as une bonne raison de le remettre en cause, justifie-le dans REPORT.md.)*

```bash
uv run pytest exercises/01_perceptron -rs
```

Avant de merger, relance la même commande en mode strict (`DLJ_STRICT=1 uv run pytest …`) :
un test encore « not started » y devient un échec.

## Pratique git : commits atomiques

1. `git switch -c ex/01-perceptron` (ouvre d'abord une issue avec le template « Exercise »).
2. Fais **plusieurs** petits commits qui ont chacun un sens : par exemple `decision_function` +
   `predict` d'abord, puis `fit`, puis le rapport.
3. Utilise `git add -p` au moins une fois pour ne commiter qu'une partie de tes modifications
   (par exemple garde un `print` de debug hors du commit).
4. Pousse, ouvre une PR avec le template, attends la CI verte, merge en *squash*.

## Pour aller plus loin

- Lance ton perceptron sur *versicolor* vs *virginica* (non séparables). Que fait `n_updates_` ?
- Que change le taux d'apprentissage `lr` quand les poids partent de zéro ? (Réponse surprenante.)
- Trace `n_updates_` par époque et la frontière avec `plot_decision_boundary`.
