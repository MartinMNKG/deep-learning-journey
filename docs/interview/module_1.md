# Fiche entretien : Module 1, NumPy from scratch

Réponds par écrit, sans regarder tes notes, puis vérifie avec ton code et tes sources.
Vise une réponse orale de 1 à 2 minutes par question.

## 1. Perceptron

Le perceptron converge-t-il toujours ? Énonce le théorème de convergence (Novikoff) et donne un jeu de données sur lequel il ne converge jamais. Que fait l'algorithme dans ce cas ?

**Ma réponse :**


## 2. Perte

Pourquoi utilise-t-on l'entropie croisée plutôt que l'erreur quadratique pour une classification avec sortie sigmoïde ? Raisonne sur le gradient quand la prédiction est très fausse.

**Ma réponse :**


## 3. Stabilité numérique

Comment calcule-t-on une softmax (et une log-softmax) sans débordement ? Pourquoi fusionner softmax et entropie croisée ?

**Ma réponse :**


## 4. Dérivation au tableau

Dérive le gradient de l'entropie croisée par rapport aux logits d'une softmax. Donne le résultat sous forme matricielle pour un batch.

**Ma réponse :**


## 5. Backward d'une couche linéaire

Pour Y = XW + b avec X de forme (n, d) et W de forme (d, k), donne dL/dX, dL/dW et dL/db avec leurs formes.

**Ma réponse :**


## 6. Autodiff

Quelle est la différence entre différentiation en mode direct et en mode inverse ? Quel est le coût de chacun pour une fonction de R^n dans R ? Pourquoi les frameworks de deep learning utilisent-ils le mode inverse ?

**Ma réponse :**


## 7. Accumulation

Pourquoi les gradients s'accumulent-ils dans `.grad` en PyTorch ? Donne un cas où c'est indispensable pour la justesse, et un cas où c'est utile volontairement.

**Ma réponse :**


## 8. Gradients qui disparaissent

Pourquoi un réseau profond avec des sigmoïdes apprend-il mal ? Qu'apporte ReLU ? Quels problèmes ReLU introduit-elle à son tour ?

**Ma réponse :**


## 9. Initialisation

Pourquoi ne pas initialiser tous les poids à zéro ? D'où viennent les formules de He et de Xavier, et quand utiliser l'une ou l'autre ?

**Ma réponse :**


## 10. Optimiseurs

Explique l'intuition du momentum. Que corrige la correction de biais d'Adam, et que se passerait-il sans elle pendant les premières itérations ?

**Ma réponse :**


## 11. Batch size

Quel est l'effet de la taille de batch sur le bruit du gradient, la vitesse d'entraînement et la généralisation ? Comment ajuster le learning rate quand on change de batch size ?

**Ma réponse :**


## 12. Vérification de gradient

Comment vérifier numériquement un gradient ? Pourquoi des différences centrées, comment choisir epsilon, et quels pièges (non-dérivabilités, float32, aléa) faussent la vérification ?

**Ma réponse :**
