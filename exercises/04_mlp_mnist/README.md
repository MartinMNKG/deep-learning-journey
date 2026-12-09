# Exercice 04 : un MLP complet en NumPy sur MNIST

**Module 1 · NumPy from scratch** · durée indicative : 4–6 h

## Objectif

Écrire à la main tout ce que `torch.nn` et `torch.optim` font pour toi : couches avec
rétropropagation **vectorisée** explicite (sans autograd), softmax + entropie croisée stable,
initialisation de He, SGD, momentum et Adam. Puis dépasser 97 % sur MNIST.

C'est l'exercice de whiteboard le plus classique en entretien ML : « écris le backward d'une
couche linéaire et de la softmax-cross-entropy ».

## Notions à maîtriser

- Backward d'une couche linéaire en batch : quelles formes ont `dL/dx`, `dL/dW`, `dL/db` ?
  Vérifie les dimensions avant d'écrire une ligne.
- Softmax + entropie croisée **fusionnées** : le gradient par rapport aux logits est très simple
  (dérive-le dans le rapport), et le *log-sum-exp* évite les débordements.
- Initialisation : pourquoi He pour ReLU et Xavier (Glorot, version normale) pour tanh ? Retrouve leurs écarts-types : les tests les vérifient sur une couche non carrée.
- Momentum (convention PyTorch), Adam et sa **correction de biais**. Lis les pages de
  documentation de `torch.optim.SGD` et `torch.optim.Adam` : les tests comparent tes
  trajectoires aux leurs, au 1e-8 près.

## Dataset

**MNIST** (LeCun et al., 1998) via [OpenML `mnist_784`](https://www.openml.org/d/554) :
70 000 chiffres manuscrits 28×28, découpage standard 60 000 / 10 000. Premier appel : environ
15 Mo téléchargés, puis mis en cache dans `data/`.

```python
from dlj.data import load_mnist

X_train, X_test, y_train, y_test = load_mnist()  # X dans [0, 1], forme (n, 784)
```

## Ce que tu codes

- `src/dlj/numpy_nn/layers.py` : `Linear`, `ReLU`, `Sequential` (`Module` et `Parameter` sont fournis).
- `src/dlj/numpy_nn/losses.py` : `SoftmaxCrossEntropy`.
- `src/dlj/numpy_nn/optim.py` : `SGD` (avec momentum), `Adam`.
- `train_mlp.py` : `train`.

## Critère de réussite

- Chaque couche, la perte et les optimiseurs collent à PyTorch.
- **Exactitude test ≥ 97 %** sur MNIST (test `slow`).

*(Seuil provisoire.)*

```bash
uv run pytest tests/numpy_nn exercises/04_mlp_mnist -rs        # rapide
uv run pytest exercises/04_mlp_mnist -m slow -rs                # entraînement complet
uv run python exercises/04_mlp_mnist/train_mlp.py               # suivre les époques
```

Avant de merger, relance les tests en mode strict (`DLJ_STRICT=1 uv run pytest …`) :
un test encore « not started » y devient un échec.

## Ablation pour le rapport

Trace, sur une même figure, la perte d'entraînement par époque pour `sgd`, `momentum` et
`adam`, avec un `lr` raisonnable pour chacun. Explique les différences.

## Pratique git : ta première release, v0.1.0

Le Module 1 est terminé : on publie une version.

1. Une fois la PR de l'exercice 04 mergée, depuis `main` à jour, crée la branche
   `chore/release-0.1.0`.
2. Passe `__version__` à `"0.1.0"` dans `src/dlj/__init__.py`.
3. Dans `CHANGELOG.md`, renomme `[Unreleased]` en `## [0.1.0] - <date>` et liste ce que le
   Module 1 a ajouté (`Added`). Garde une section `[Unreleased]` vide au-dessus.
4. Mets à jour le tableau de progression du README (✅ et résultats obtenus).
5. Commit `chore(release): v0.1.0`, PR, merge.
6. Sur `main` à jour :
   ```bash
   git tag -a v0.1.0 -m "Module 1: NumPy from scratch"
   git push origin v0.1.0
   ```
   Explique dans ton rapport la différence entre un tag annoté et un tag léger, et pourquoi on
   tague **après** le merge.
7. Sur GitHub : *Releases → Draft a new release*, choisis `v0.1.0` et colle la section du changelog.

## Pour aller plus loin

- Ajoute `Dropout` (avec les modes `train()` / `eval()`) et un *weight decay* dans `SGD`.
- Remplace ta boucle de couches par ton autograd de l'exercice 03 : même résultat ? Plus lent ?
- Affiche les 20 chiffres de test les plus mal classés.
