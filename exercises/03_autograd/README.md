# Exercice 03 : un moteur d'autograd

**Module 1 · NumPy from scratch** · durée indicative : 4–6 h

## Objectif

Comprendre ce que fait `loss.backward()` en PyTorch en le **réécrivant** : une classe `Tensor`
qui enregistre le graphe de calcul et applique la règle de la chaîne en mode inverse (*reverse
mode*). Puis entraîner un petit MLP avec ce moteur, sans rien d'autre que NumPy.

## Notions à maîtriser

- Graphe de calcul, règle de la chaîne, gradient *amont* (`out.grad`) et *local*.
- Mode inverse vs mode direct : pourquoi le mode inverse est le bon choix pour une perte scalaire
  et des millions de paramètres.
- Tri topologique : dans quel ordre appeler les `_backward` ?
- **Accumulation** : un nœud utilisé deux fois (`x * x + x`) reçoit la somme des contributions.
- **Broadcasting** : l'opérande `(4,)` ajouté à un `(3, 4)` doit recevoir un gradient `(4,)`.
  C'est le rôle de `_unbroadcast`.

## Ordre conseillé

1. `__add__`, `__mul__` et `backward` sur des scalaires, puis `sum`. Fais passer
   `test_node_reuse_accumulates`.
2. `_unbroadcast`, puis les autres opérations binaires.
3. `__matmul__`, puis les opérations unaires, `mean`, `reshape`, `T`.
4. `train_moons.py`.

Astuce : `__sub__`, `__truediv__` et `__neg__` peuvent s'écrire à partir d'autres opérations.
Vérifie chaque opération avec ton `numerical_gradient` de l'exercice 02 avant de lancer les tests.

## Datasets

- **Two moons** (`sklearn.datasets.make_moons`, bruit 0.2) : deux demi-lunes imbriquées, non
  séparables linéairement.
- **XOR** : quatre nuages gaussiens, le cas d'école qu'un perceptron ne sait pas résoudre
  (Minsky & Papert, 1969).

```python
from dlj.data import make_moons_split, make_xor
```

## Ce que tu codes

- `src/dlj/numpy_nn/autograd.py` : toutes les méthodes de `Tensor`, et `_unbroadcast`.
- `train_moons.py` : `build_mlp`, `forward`, `train`, `accuracy`.

## Critère de réussite

- Chaque opération donne les mêmes valeurs et les mêmes gradients que PyTorch (float64, tolérance 1e-6).
- Two moons : exactitude test ≥ 97 % en moins de 30 s.
- XOR : 100 % avec un réseau `[2, 8, 1]`.

*(Seuils provisoires.)*

```bash
uv run pytest tests/numpy_nn/test_autograd.py exercises/03_autograd -rs
```

Avant de merger, relance la même commande en mode strict (`DLJ_STRICT=1 uv run pytest …`) :
un test encore « not started » y devient un échec.

## Pratique git : issues liées et relecture

1. Ouvre une issue « ex03: autograd » sur GitHub avec le template, et découpe-la en cases à cocher.
2. Dans la description de la PR, écris `Closes #<numéro>` : l'issue se fermera au merge.
3. Avant de merger, relis **ton propre diff** dans l'onglet *Files changed*, et laisse-toi au moins un
   commentaire de relecture (un nom de variable, un cas limite…). Corrige-le dans un commit
   `refactor(ex03): …`.

## Pour aller plus loin

- Ajoute `__getitem__` (indexation) et `max`, puis une `softmax` stable.
- Dessine le graphe d'une petite expression (graphviz) à partir de `_parents` et `_op`.
- Compare la vitesse de ton moteur et de PyTorch CPU sur le même MLP.
