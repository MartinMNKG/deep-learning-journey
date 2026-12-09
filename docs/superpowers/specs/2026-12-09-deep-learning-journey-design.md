# Deep Learning Journey — design

Date : 2026-12-09 · Statut : brouillon, en attente d'approbation

## 1. Intention

Martin prépare des entretiens d'**ingénieur ML**. Il a déjà une expérience PyTorch réelle (thèse
`ai_reacting_flows` : MLP de régression sur données tabulaires scientifiques, NN_manager, couches
custom, tests a priori / rollout, essai de GNN) et une pratique git intermédiaire (branches feature,
worktrees, merges, CI GitHub, pytest).

Il veut :
1. **s'entraîner sur les réseaux de neurones du plus simple au plus complexe**, en codant lui-même les
   solutions, sur de **vraies bases de données publiques** ;
2. **progresser en git** au passage, de façon visible en entretien ;
3. un **dépôt public GitHub** qui sert de vitrine aux recruteurs.

Succès = à la fin, Martin peut (a) dériver/coder une rétropropagation, une convolution, une attention
sans framework, (b) entraîner et évaluer proprement CNN / RNN / Transformer / GNN / modèle génératif,
(c) montrer un dépôt dont l'historique, les PR, la CI et les releases racontent une progression d'ingénieur.

## 2. Objectifs, non-objectifs, anti-objectifs

**Objectifs**
- Parcours de ~16 exercices progressifs, chacun : énoncé, dataset public réel, critère de réussite chiffré,
  squelette à compléter, tests automatiques, rapport de résultats.
- Une librairie maison `dlj` (installable) qui grandit au fil des modules et est réutilisée d'un exercice à l'autre.
- Une pratique git **imposée par exercice**, plus un bac à sable `git-dojo` pour les manipulations destructives.

**Non-objectifs**
- Pas de cours théorique complet (liens vers ressources de référence seulement).
- Pas de recherche d'état de l'art ; les cibles sont des baselines solides, pas des records.
- Pas de régression tabulaire MLP simple « à la thèse » : déjà maîtrisée.

**Anti-objectifs (échec même si « ça marche »)**
- **Claude écrit les solutions.** Le scaffolding (énoncés, squelettes `raise NotImplementedError`,
  tests, téléchargeurs de données, CI) est fourni ; le corps des fonctions à apprendre, jamais.
  Les tests ne doivent pas révéler la solution (tester des propriétés, des formes, des gradients
  numériques, une comparaison à une référence PyTorch pour les parties NumPy).
- Un dépôt qui ressemble à une collection de tutos copiés.
- Datasets ou checkpoints versionnés dans git ; secrets dans l'historique public.
- Un historique public sale (« wip », « last version », merges en cascade) : le dojo sert à casser, pas le dépôt public.

## 3. Contraintes

- Machine : RTX 3070 8 Go, 12 cœurs, 15 Go RAM, Linux. Chaque exercice doit tenir en < ~1 h d'entraînement sur ce GPU
  (et les exercices NumPy en quelques minutes CPU).
- Python système 3.14 : utiliser un environnement géré (uv, Python 3.12) pour garantir la compatibilité PyTorch. *(appel de Claude)*
- `gh` (GitHub CLI) n'est pas installé ; création du dépôt distant et PR faites par Martin (UI web ou `gh` qu'il installe).
- Données téléchargées à la demande par script (`dlj.data`), stockées dans `data/` ignoré par git.

## 4. Approches envisagées

| Approche | Pour | Contre |
|---|---|---|
| **A. Un dépôt-parcours + librairie `dlj` qui grandit** *(choisie)* | Historique cohérent sur des mois, code réutilisé, CI sur tout, releases taguées par module : profil « ingénieur » | Rigueur de packaging/tests dès le départ |
| B. Un dépôt par exercice | Petits dépôts simples à montrer | 15 repos façon tutos, fil conducteur perdu |
| C. A + 2–3 projets phares extraits en dépôts dédiés à la fin | Vitrine dédiée pour les gros projets | Évolution possible de A, à décider plus tard |

Martin a choisi **A**. C reste ouvert.
Dans tous les cas : un dépôt **local séparé `git-dojo/`** pour les exercices git destructifs, afin de garder l'historique public propre.

## 5. Ce qui est décidé

### 5.1 Structure du dépôt (racine = `WORK_AI_1/`, nom GitHub proposé `deep-learning-journey`)

```
deep-learning-journey/
├── README.md                 # vitrine EN : parcours, tableau des résultats, badges CI/coverage
├── pyproject.toml            # package dlj, extras [dev], ruff, pytest
├── src/dlj/                  # librairie qui grandit
│   ├── data/                 # téléchargeurs + loaders par dataset
│   ├── numpy_nn/             # Module 1 : autograd, couches, optimiseurs NumPy
│   ├── torch_utils/          # boucle d'entraînement, seed, logging, configs
│   └── ...
├── exercises/
│   └── NN_nom/
│       ├── README.md         # énoncé (FR), dataset, critère de réussite, consigne git
│       ├── solution.py       # squelette à compléter par Martin (ou dans src/dlj/, voir 5.5)
│       ├── tests/            # tests pytest (rapides en CI, marqueur `slow` pour entraînements)
│       └── REPORT.md         # rempli par Martin : résultats, courbes, ce qu'il a appris
├── docs/                     # specs, fiches entretien (questions classiques par module)
├── .github/workflows/ci.yml  # lint + tests rapides, matrice Python
├── .github/PULL_REQUEST_TEMPLATE.md
├── CHANGELOG.md              # alimenté à chaque release
└── .pre-commit-config.yaml
```
Langue : **code, README racine, commits, PR en anglais** (vitrine recruteurs) ; **énoncés en français** (apprentissage). *(appel de Claude)*

### 5.2 Parcours ML (du plus simple au plus complexe)

| # | Exercice | Dataset (source publique) | Ce que Martin code | Critère de réussite |
|---|---|---|---|---|
| **Module 1 — NumPy from scratch** (release v0.1) |
| 01 | Perceptron | Iris, 2 classes (UCI / `sklearn.datasets`) | règle du perceptron, frontière de décision | 100 % sur setosa vs versicolor |
| 02 | Régression logistique + descente de gradient | Breast Cancer Wisconsin (UCI / sklearn) | sigmoïde, BCE, gradient analytique, standardisation | ≥ 95 % test, gradient check < 1e-6 |
| 03 | Mini-autograd | Two moons, XOR (`make_moons`, synthétique) | graphe de calcul, backward par tri topologique | gradients = PyTorch à 1e-6 ; moons ≥ 97 % |
| 04 | MLP NumPy complet | MNIST (OpenML `mnist_784`) | Linear/ReLU/softmax-CE vectorisés, SGD, momentum, Adam, init He | ≥ 97 % test |
| **Module 2 — PyTorch rigoureux, classification** (v0.2) |
| 05 | Port PyTorch + bonnes pratiques | Fashion-MNIST (torchvision) | Dataset/DataLoader, boucle train/eval réutilisable dans `dlj.torch_utils`, seed, checkpoint | ≥ 89 % test, run reproductible |
| 06 | Tabulaire déséquilibré | Adult Income (UCI) | embeddings catégoriels, métriques F1/ROC-AUC, comparaison vs gradient boosting | ROC-AUC ≥ 0.90, analyse écrite vs baseline |
| 07 | Étude régularisation / optimisation | CIFAR-10 sous-ensemble (torchvision) | dropout, weight decay, BatchNorm, LR schedules, configs YAML, suivi d'expériences | tableau d'ablation + courbes dans REPORT |
| **Module 3 — Vision / CNN** (v0.3) |
| 08 | Convolution from scratch + CNN | CIFAR-10 | conv2d forward/backward NumPy (im2col), puis CNN PyTorch | conv = `F.conv2d` à 1e-5 ; CNN ≥ 80 % |
| 09 | ResNet + augmentation + transfer learning | Oxford-IIIT Pet (torchvision) | bloc résiduel, augmentations, fine-tuning d'un ResNet pré-entraîné | ≥ 85 % test (37 races) |
| **Module 4 — Séquences** (v0.4) |
| 10 | RNN / LSTM caractère | Tiny Shakespeare (fichier texte public) | cellule LSTM à la main, BPTT tronquée, échantillonnage | perte val ≤ 1.6 nats/char, texte généré |
| 11 | Prévision de séries temporelles | Jena Climate (Max Planck Institute) | fenêtrage, LSTM vs baseline naïve et persistance, rollout multi-pas | bat la persistance sur 24 h de MAE |
| **Module 5 — Attention / Transformers** (v0.5) |
| 12 | Transformer décodeur from scratch | Tiny Shakespeare | self-attention masquée, multi-head, positionnel, bloc pre-LN (sans `nn.Transformer`) | perte val < LSTM de l'ex. 10 |
| 13 | Classification de texte | AG News (Hugging Face `ag_news`) | tokenisation, son Transformer vs fine-tuning DistilBERT | ≥ 90 % (fine-tuning), comparaison écrite |
| **Module 6 — Avancé** (v0.6) |
| 14 | GNN | Cora (Planetoid) | GCN avec matrice d'adjacence normalisée, sans PyG pour le modèle | ≥ 80 % test |
| 15 | Modèles génératifs | MNIST / Fashion-MNIST | VAE (ELBO, reparamétrisation), puis DDPM simple | échantillons lisibles, ELBO rapportée |
| **Module 7 — ML engineering** (v1.0) |
| 16 | Mise en production | modèle de l'ex. 09 ou 13 | export ONNX/TorchScript, API d'inférence FastAPI, Dockerfile, tests de l'API, benchmark latence | `docker run` + requête qui répond, latence documentée |

Chaque module se termine par une **fiche entretien** (`docs/interview/module_N.md`) : questions classiques
(ex. « pourquoi le gradient disparaît dans un RNN ? », « complexité de l'attention ») à laquelle Martin répond par écrit.

### 5.3 Parcours git (intégré aux exercices)

Règles permanentes à partir de l'ex. 01 : une branche `ex/NN-nom` par exercice, commits conventionnels
(`feat:`, `fix:`, `test:`, `docs:`, `refactor:`), PR avec template, merge en **squash ou rebase** (historique linéaire sur `main`),
`main` protégée (CI verte obligatoire), pre-commit (ruff + format).

Compétence git ajoutée à chaque étape :

| Étape | Pratique git |
|---|---|
| Module 0 (setup) | `init`, `.gitignore`, premier commit, remote, pre-commit, CI GitHub Actions, protection de branche |
| 01 | commits atomiques, `git add -p` |
| 02 | `git rebase -i` (squash/fixup/reword) avant PR, `commit --fixup` + `--autosquash` |
| 03 | issues GitHub liées aux PR (`Closes #n`), revue de son propre diff |
| 04 | **release v0.1** : tag annoté, semver, CHANGELOG, GitHub Release |
| 05 | conflit de merge provoqué volontairement (deux branches modifient `torch_utils`) et résolu par rebase |
| 06 | `git stash`, travail interrompu, `git worktree` pour deux expériences en parallèle |
| 07 | `git bisect` pour retrouver le commit qui dégrade l'accuracy (scénario préparé) |
| 08 | `cherry-pick` d'un correctif vers une branche de release |
| 09–11 | `git blame` / `log -S` / `log -L` pour enquêter ; hooks git perso |
| 12–13 | CI avancée : matrice, cache pip, badge coverage, job `slow` manuel |
| 14–16 | releases continues, `git revert` d'une release cassée, tag de hotfix |

**`git-dojo/`** (dépôt local séparé, non publié) : ~10 scénarios scriptés. Chaque scénario a un `setup.sh`
qui fabrique un dépôt dans un état cassé et un `check.sh` qui vérifie la réparation :
commit perdu (reflog), rebase raté (`ORIG_HEAD`), HEAD détachée, reset --hard accidentel, secret commité
(`git filter-repo`), merge vs rebase sur la même situation, revert vs reset, bisect, conflit à 3 voies, réécriture d'auteur.

### 5.4 Ce que Claude fournit vs ce que Martin code

- **Claude** : structure, packaging, CI, templates, téléchargeurs `dlj.data`, énoncés, squelettes de fonctions
  (signatures + docstrings + `raise NotImplementedError`), tests, scénarios du dojo. Livrés **module par module**,
  pas tout d'un coup, pour que l'historique git reflète une progression réelle.
- **Martin** : le corps de chaque fonction marquée à compléter, les entraînements, `REPORT.md`, les fiches entretien,
  les commits/PR/releases eux-mêmes (Claude peut relire une PR sur demande, sans écrire la solution).

### 5.5 Décisions précisées après relecture *(appels de Claude, à vérifier par Martin)*

- **Périmètre du premier plan** : Module 0 (setup) + Module 1 (ex. 01–04) détaillés et livrés, plus les 3 premiers
  scénarios du dojo. Les modules 2–7 restent esquissés ; chacun aura son propre plan au moment où Martin l'attaque.
- **Où vit le code** : ce qui est réutilisé plus tard va dans `src/dlj/` (autograd, couches, optimiseurs, `torch_utils`,
  `data`) ; ce qui est propre à un exercice reste dans `exercises/NN/`. Chaque énoncé indique les fichiers à compléter.
- **Squelettes, tests et CI verte** : un `conftest.py` transforme un `NotImplementedError` en *skip* (« exercice non
  commencé ») ; la CI reste verte sur `main` tant qu'un exercice n'est pas commencé, et un exercice commencé doit passer.
  Le README affiche la progression (fait / à faire).
- **CI** : PyTorch CPU-only ; matrice Python 3.12 + 3.13 ; tests `slow` (entraînements complets, téléchargements)
  exclus de la CI, lancés localement par Martin.
- **Seuils** : les critères chiffrés sont **provisoires** (non validés par une solution de référence) ; Martin peut les
  ajuster en le justifiant dans `REPORT.md`.
- **Scénarios git préparés** : le `bisect` (ex. 07) se fait dans `git-dojo/` ; le conflit de l'ex. 05 est réel, créé par
  Martin sur ses propres branches avant le rebase, donc rien d'artificiel n'atterrit sur `main`.
- **Dojo** : 3 scénarios livrés avec le Module 0, puis 1 à 2 par module.
- **Historique git** *(décidé par Martin)* : Claude écrit le scaffolding **sans jamais commiter** ; Martin fait tous les
  commits, PR et releases, y compris le commit initial. En entretien, il précise que la structure des exercices a été
  générée et que les solutions sont les siennes.
- **Ex. 16** : modèle de l'ex. 09 par défaut. Réseau autorisé pour les téléchargements, uniquement hors CI.

## 6. Laissé au builder

- Outil d'environnement exact (uv recommandé), version Python précise compatible avec la dernière version de PyTorch.
- URLs exactes de téléchargement et sommes de contrôle ; repli si une source tombe (miroirs OpenML / HF / torchvision).
- Seuils de tests précis (tolérances numériques), découpage des tests rapides vs `slow`.
- Format du suivi d'expériences (CSV/TensorBoard simple ; pas de service externe imposé).
- Contenu détaillé des énoncés et des fiches entretien.
