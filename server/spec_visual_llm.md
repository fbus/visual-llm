# Spécification — Visual LLM : Visualiser le fonctionnement d'un LLM

## 1. Contexte et objectifs

### 1.1 Pourquoi cette application ?

Cette application web est un **outil pédagogique de présentation** destiné à accompagner un talk de 50 minutes sur le context engineering. Elle permet de montrer visuellement, en direct, ce qui se passe "sous le capot" d'un LLM quand il reçoit un prompt et génère une réponse.

L'audience cible est constituée de développeurs, testeurs et ops qui utilisent des assistants de code (Copilot, etc.) au quotidien mais n'ont pas de formation en machine learning. L'application doit rendre **concret et visuel** ce qui est habituellement abstrait.

### 1.2 Objectifs pédagogiques

L'application doit permettre au présentateur de démontrer visuellement :

1. **La tokenization** : le texte n'est pas traité lettre par lettre ni mot par mot, mais découpé en tokens (sous-mots). Un mot bien orthographié = peu de tokens. Un mot mal orthographié = beaucoup plus de tokens. Un mot courant en anglais = moins de tokens que son équivalent en français (si le modèle est biaisé anglais).
2. **L'embedding** : chaque token est converti en un vecteur de nombres flottants. Des tokens sémantiquement proches ont des vecteurs proches. C'est ce mécanisme qui donne au modèle sa compréhension du sens.
3. **La matrice d'attention** : le cœur du transformer. Chaque token "regarde" tous les autres tokens pour déterminer lesquels sont importants pour lui. Plus le contexte est long, plus l'attention se dilue — d'où l'importance de cibler le contexte (RAG).
4. **La génération itérative** : le LLM ne génère qu'un token à la fois, en choisissant parmi des probabilités. Il recommence ensuite avec le nouveau contexte. Les layers (couches) du transformer raffinent la matrice d'attention à chaque itération.
5. **Le lien avec le context engineering** : trop de contexte = attention diffuse = réponses moins précises. Le RAG, les instructions ciblées, les skills sont des moyens de fournir un contexte pertinent et focalisé.

### 1.3 Principes de design

- **Simplicité** : interface minimaliste, pas de framework CSS lourd. L'attention est sur les visualisations, pas sur le chrome.
- **Tout visible en 1080p** : chaque page doit tenir entièrement dans un écran 1920×1080 sans scroll vertical. C'est une contrainte forte de présentation en live.
- **Interactivité contrôlée** : le présentateur avance étape par étape avec des boutons. Pas d'animation automatique incontrôlable.
- **Données réelles, calculs simulés** : la tokenization utilise un vrai vocabulaire (vocab.json). L'attention et la génération sont simulées de manière pédagogiquement cohérente, pas de vrai LLM derrière.

### 1.4 Référence d'inspiration

L'application s'inspire de [llm-text-tokenization](https://github.com/glaforge/llm-text-tokenization) de Guillaume Laforge, qui propose une visualisation des tokens avec coloration par token et affichage de l'ID au survol. Notre application reprend ce principe pour l'étape 1 et l'étend avec les étapes d'attention et de génération.

---

## 2. Navigation générale

L'application comporte **4 onglets** (tabs) affichés en haut de page, permettant de naviguer entre les 4 étapes. Le prompt saisi à l'étape 1 est conservé et réutilisé dans les étapes suivantes. L'onglet actif est visuellement mis en évidence.

Disposition des onglets :
```
[ 1. Tokenization & Embedding ] [ 2. Attention (Layer 1) ] [ 3. Layers ] [ 4. Génération ]
```

Chaque onglet correspond à une "page" (contenu affiché/masqué par JS, pas de rechargement). Le passage d'un onglet au suivant est aussi possible via un bouton "Étape suivante →" en bas de chaque page.

---

## 3. Étape 1 — Tokenization & Embedding

### 3.1 Objectif pédagogique

Montrer que le texte est découpé en tokens, que chaque token a un ID numérique dans un vocabulaire fixe, et que chaque ID est ensuite transformé en un vecteur dense (embedding). Faire comprendre que l'orthographe, la langue et la fréquence d'un mot impactent directement le nombre de tokens.

### 3.2 Layout de la page (du haut vers le bas)

```
┌─────────────────────────────────────────────────────────────┐
│  Tabs: [ 1. Tokenization ● ] [ 2. Attention ] [ 3. Output ]│
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Zone de saisie (textarea)                                  │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ Texte libre, hauteur dynamique (min 3 lignes,        │  │
│  │ max 8 lignes), word-wrap activé, largeur 100%        │  │
│  │ du conteneur (max ~900px centré)                     │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                             │
│  [ Tokeniser ]                        Compteur: 42 tokens   │
│                                                             │
│  Zone de visualisation des tokens                           │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ ┌──────┐┌────┐┌──────────┐┌───┐┌────────┐┌───┐      │  │
│  │ │token1││tok ││ token3   ││ t ││token5  ││...│      │  │
│  │ └──────┘└────┘└──────────┘└───┘└────────┘└───┘      │  │
│  │ Chaque token = span avec fond coloré (HSL basé      │  │
│  │ sur le contenu du token, comme l'app de référence)   │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                             │
│  Zone d'info token (visible au survol d'un token)           │
│  ┌───────────────────────────────────────────────────────┐  │
│  │ Token: "Bonj"    ID: 13153                            │  │
│  │ Embedding (64 dim):                                   │  │
│  │ ┌─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬──────────────────┐ │  │
│  │ │▓│░│▓│▒│░│▓│░│▒│▓│░│▓│▒│░│▓│░│ ... (heatmap 1×64)│ │  │
│  │ └─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴──────────────────┘ │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                             │
│                              [ Étape suivante → ]           │
└─────────────────────────────────────────────────────────────┘
```

### 3.3 Comportement détaillé

#### Champ de saisie
- `<textarea>` pleine largeur du conteneur (max 900px centré horizontalement).
- Hauteur dynamique : min 3 lignes, max 8 lignes, scroll interne au-delà.
- `word-wrap: break-word` pour éviter le débordement horizontal.
- Placeholder : *"Collez votre texte ici..."*

#### Bouton "Tokeniser"
- Envoie le texte au backend (`POST /api/tokenize`).
- Reçoit en retour : liste de `{id, text, embedding}` pour chaque token.
- Pendant le chargement : bouton désactivé + indicateur de chargement.

#### Zone de visualisation des tokens
- Inline-flow : les tokens s'enchaînent comme du texte, avec retour à la ligne naturel.
- Chaque token est un `<span>` avec :
  - Fond coloré via `hsl(hash(text) % 360, 80%, 85%)` — même algo que l'app de référence (fonction `toHslAngle`).
  - Padding léger (4px 2px), border-radius 3px, margin 1px.
  - Police monospace pour les tokens de code, proportionnelle sinon.
  - Les espaces et retours à la ligne sont rendus visibles (ex : `·` pour espace, `↵` pour newline) au sein de chaque token.
- Le compteur total de tokens est affiché à côté du bouton.

#### Infobulle / panneau de détail au survol
- Au survol (`mouseenter`) d'un token, un panneau fixe sous la zone de tokens affiche :
  - Le texte du token, entre guillemets.
  - Son ID numérique dans le vocabulaire.
  - Son vecteur d'embedding sous forme de **heatmap horizontale** (barre de 64 cellules colorées, bleu froid → rouge chaud).
- Ce panneau reste affiché tant qu'un token est survolé, et disparaît quand la souris quitte les tokens.
- Pas de tooltip natif — un panneau dédié est plus lisible en présentation.

---

## 4. Étape 2 — Attention (Layer 1)

### 4.1 Objectif pédagogique

Montrer comment le premier layer du transformer calcule l'attention entre tokens. Cette étape introduit deux concepts clés :
- **Le masque causal** : dans un modèle autorégressif (GPT, Mistral, Qwen), le token i ne peut "regarder" que les tokens j ≤ i (les tokens précédents et lui-même). Cela produit une matrice **triangulaire inférieure**. Les cellules au-dessus de la diagonale sont toujours vides (masquées).
- **La dilution de l'attention** : plus on ajoute de tokens, plus le softmax répartit les poids sur un grand nombre de positions → les poids deviennent moins contrastés.

La matrice est **dynamique** : sa taille est N×N où N = nombre de tokens du prompt.

### 4.2 Layout de la page

```
┌─────────────────────────────────────────────────────────────────────┐
│ [ 1. Tokenization ] [ 2. Attention ● ] [ 3. Layers ] [ 4. Output ] │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Séquence de tokens (lecture seule)                                 │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │ ┌──────┐┌────┐┌──────┐┌───┐┌────────┐┌───┐                  │  │
│  │ │token1││tok ││token3││ t ││token5  ││...│                  │  │
│  │ │ actif││gris││ gris ││gri││ gris   ││   │                  │  │
│  │ └──────┘└────┘└──────┘└───┘└────────┘└───┘                  │  │
│  │ Le curseur (bordure bleue) indique le token en cours         │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  [ ▶ Token suivant ]  [ ▶▶ Appliquer tout ]   Token 3 / 12         │
│                                                                     │
│  Matrice d'attention N×N (masque causal = triangulaire)             │
│  ┌──────────────────────────────────────────┐                       │
│  │       t1   t2   t3   t4   t5  ...        │  ← labels colonnes   │
│  │  t1 │ 1.0│    │    │    │    │           │                       │
│  │  t2 │ .3 │ .7 │    │    │    │           │                       │
│  │  t3 │ .1 │ .4 │ .5 │    │    │           │                       │
│  │  t4 │    │    │    │    │    │           │  ← pas encore rempli  │
│  │  t5 │    │    │    │    │    │           │                       │
│  │     └────┴────┴────┴────┴────┘           │                       │
│  │                                          │                       │
│  │  ▓ = poids fort   ░ = poids faible       │                       │
│  │  gris = masqué (au-dessus diagonale)     │                       │
│  │  blanc = pas encore calculé              │                       │
│  └──────────────────────────────────────────┘                       │
│                                                                     │
│                                  [ Étape suivante → ]               │
└─────────────────────────────────────────────────────────────────────┘
```

### 4.3 Comportement détaillé

#### Séquence de tokens (en haut)
- Reprise de la visualisation de l'étape 1, en lecture seule.
- Un **curseur visuel** (bordure bleue épaisse) indique le dernier token consommé.
- Les tokens non encore consommés apparaissent légèrement grisés (`opacity: 0.4`).

#### Boutons de contrôle
- **"▶ Token suivant"** : consomme le token suivant, calcule une ligne de la matrice d'attention (pour la ligne i, seules les colonnes 0..i sont remplies — masque causal). Le curseur avance d'un cran.
- **"▶▶ Appliquer tout"** : consomme tous les tokens restants. Animation progressive (~100ms par token) pour montrer le triangle se remplir ligne par ligne.
- **Compteur** : affiche "Token X / N".

#### Matrice d'attention (N×N, dynamique)
- Affichée comme un **canvas HTML**.
- **Taille dynamique** : la taille de la cellule s'adapte pour que la matrice tienne dans un carré de **640×640 pixels max** :
  - `cell_size = min(10, floor(640 / N))` pixels par cellule.
  - Pour N ≤ 64 : cellules de 10px → matrice ≤ 640px.
  - Pour N > 64 : cellules rétrécissent (ex: N=128 → 5px/cellule). Au-delà de N=128, afficher un avertissement "prompt très long, visualisation dégradée".
- **Forme triangulaire** : seules les cellules (i, j) avec j ≤ i sont remplies. Les cellules j > i sont affichées en gris foncé (#d0d0d0) pour montrer visuellement le masque causal. Les cellules pas encore calculées (i > curseur) restent en blanc.
- **3 états visuels de cellule** :
  - Gris foncé (#d0d0d0) : masquée (au-dessus de la diagonale) — le token ne peut pas voir le futur.
  - Blanc (#ffffff) : pas encore calculée (en dessous de la diagonale, mais token pas encore consommé).
  - Heatmap (blanc → orange → rouge) : calculée, avec un poids entre 0 et 1.
- **Labels d'axes** : afficher le texte du token (tronqué à 3-4 chars) le long des deux axes. Si N > 40, les labels deviennent illisibles — les masquer et ne les afficher qu'au survol.
- **Animation** : quand un token est consommé, sa ligne se remplit de gauche à droite avec une transition (~200ms).
- **Survol** : au survol d'une cellule, afficher `"token_i → token_j : 0.42"` dans une infobulle.

#### Calcul côté backend
- Le backend maintient l'état en mémoire (session unique).
- `POST /api/attention/step` : pour le token à l'index `step`, calcule les poids d'attention pour les positions 0 à `step` :
  - $Q_i = W_q \cdot e_i$, $K_j = W_k \cdot e_j$ pour $j \in [0, i]$
  - $\text{score}_{i,j} = \frac{Q_i \cdot K_j^T}{\sqrt{d}}$ avec $d = 64$
  - Pour $j > i$ : $\text{score}_{i,j} = -\infty$ (masque causal)
  - $\text{attention}_{i,:} = \text{softmax}(\text{scores}_{i,:})$
  - $W_q$ et $W_k$ sont des matrices 64×64, fixes (seed 42), simulant les poids du **layer 1**.
- `POST /api/attention/all` : calcule toutes les lignes d'un coup, retourne la matrice complète.
- Le résultat est une matrice N×N triangulaire inférieure avec des valeurs [0,1].

### 4.4 Points de vigilance

- La matrice est **toujours** triangulaire. C'est un point pédagogique important : le modèle ne peut pas "regarder dans le futur".
- L'effet de **dilution** est naturel : la ligne 1 a 1 seule valeur (1.0 pour le token lui-même). La ligne 2 répartit sur 2 tokens. La ligne N répartit sur N tokens → poids moyens plus faibles.
- Si N > 128, avertir l'utilisateur et suggérer un prompt plus court.

---

## 5. Étape 3 — Layers (couches du transformer)

### 5.1 Objectif pédagogique

Montrer que le transformer n'applique pas une seule fois l'attention, mais passe les données à travers **plusieurs couches (layers)** successives. Chaque layer :
1. Calcule une **nouvelle matrice d'attention** avec des poids Q, K, V propres à cette couche.
2. Applique un **MLP (feedforward)** qui transforme chaque vecteur de token indépendamment.

Le résultat est que la compréhension du modèle se raffine à chaque couche. Le présentateur explique à l'oral que le nombre de layers dépend du modèle (32 pour Mistral 7B, 80+ pour les gros modèles).

### 5.2 Layout de la page

```
┌─────────────────────────────────────────────────────────────────────┐
│ [ 1. Tokenization ] [ 2. Attention ] [ 3. Layers ● ] [ 4. Output ] │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Colonne gauche (55%)              │ Colonne droite (45%)           │
│  ┌──────────────────────────────┐  │ ┌────────────────────────────┐ │
│  │                              │  │ │                            │ │
│  │  Matrice d'attention N×N     │  │ │  Layer actuel : 2 / 6     │ │
│  │  (heatmap triangulaire)      │  │ │                            │ │
│  │  ~500×500px                  │  │ │  ┌────────────────────┐    │ │
│  │                              │  │ │  │ Dernière action :  │    │ │
│  │  Les valeurs changent à      │  │ │  │ "Attention Layer 2"│    │ │
│  │  chaque action               │  │ │  └────────────────────┘    │ │
│  │                              │  │ │                            │ │
│  │  Le triangle est toujours    │  │ │  [ Recalculer Attention ]  │ │
│  │  présent (masque causal)     │  │ │                            │ │
│  │                              │  │ │  Recalcule la matrice      │ │
│  │                              │  │ │  d'attention avec les      │ │
│  │                              │  │ │  poids du layer courant    │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  [ Appliquer MLP ]         │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  Transforme les vecteurs   │ │
│  │                              │  │ │  de chaque token           │ │
│  │                              │  │ │  (feedforward indépendant) │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  ─────────────────────     │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  Explication :             │ │
│  │                              │  │ │  "Chaque layer est comme   │ │
│  │                              │  │ │   un expert qui relit le   │ │
│  │                              │  │ │   texte et affine sa       │ │
│  │                              │  │ │   compréhension."          │ │
│  └──────────────────────────────┘  │ └────────────────────────────┘ │
│                                                                     │
│                                      [ Étape suivante → ]           │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.3 Comportement détaillé

#### Matrice d'attention (colonne gauche)
- Reprend la matrice d'attention calculée à l'étape 2.
- Toujours affichée en heatmap triangulaire (masque causal conservé à chaque layer).
- À chaque action, la matrice est mise à jour avec une **animation de transition** (~300ms) pour que les changements soient visibles. Les cellules qui changent significativement "pulsent" brièvement.

#### Bouton "Recalculer Attention"
- Simule le calcul d'une **nouvelle matrice d'attention** avec les poids Q, K du layer courant.
- Appel backend : `POST /api/layers/attention`.
- Le backend recalcule la matrice d'attention à partir des **vecteurs courants** des tokens (pas les embeddings initiaux — les vecteurs transformés par les layers précédents) et des poids $W_q^{(l)}, W_k^{(l)}$ du layer $l$.
- La matrice **reste triangulaire** (masque causal s'applique à chaque layer).
- Les valeurs changent : certains poids sont accentués, d'autres diminuent, montrant l'effet de raffinement.
- Le compteur de layer ne s'incrémente pas encore — il faut aussi appliquer le MLP.

#### Bouton "Appliquer MLP"
- Simule l'application du feedforward (MLP) sur chaque vecteur de token.
- Appel backend : `POST /api/layers/mlp`.
- Le MLP transforme chaque vecteur **indépendamment** (pas de matrice d'attention ici) :
  - $h_i = \text{ReLU}(W_{ff1}^{(l)} \cdot v_i + b_1)$
  - $v_i' = W_{ff2}^{(l)} \cdot h_i + b_2$
  - Avec $W_{ff1}$ de taille 64→256 et $W_{ff2}$ de taille 256→64 (expansion puis compression).
- **Effet visuel sur la matrice** : le MLP ne modifie pas directement la matrice d'attention, mais transforme les vecteurs. Pour montrer visuellement l'impact, la matrice d'attention est re-affichée avec un léger **randomize** des valeurs existantes (±5-10% de variation), simulant le fait que les vecteurs transformés changeraient les scores d'attention si on les recalculait.
- Le compteur de layer **s'incrémente** après le MLP : "Layer 2 / 6", "Layer 3 / 6", etc.

#### Flux d'un layer complet
Un layer complet = "Recalculer Attention" + "Appliquer MLP". Le présentateur clique sur les deux boutons en séquence. En option, un bouton **"Layer complet"** peut enchaîner les deux actions automatiquement.

#### Nombre de layers
- Prégénérer **6 jeux de poids** (attention + MLP) au démarrage du serveur.
- Après 6 layers, les boutons se désactivent et un message apparaît : "Tous les layers ont été appliqués. Passez à l'étape suivante."

### 5.4 Calcul côté backend

#### Recalcul de l'attention (`POST /api/layers/attention`)
- Le backend maintient les **vecteurs courants** de chaque token (initialisés aux embeddings, puis transformés par les MLP).
- Pour le layer $l$ :
  - $Q_i = W_q^{(l)} \cdot v_i$, $K_j = W_k^{(l)} \cdot v_j$ pour tous les tokens.
  - $\text{score}_{i,j} = \frac{Q_i \cdot K_j^T}{\sqrt{64}}$ pour $j \leq i$, $-\infty$ sinon.
  - $\text{attention}_{i,:} = \text{softmax}(\text{scores}_{i,:})$
- Les poids $W_q^{(l)}, W_k^{(l)}$ sont des matrices 64×64, fixes par layer (seed = 42 + l).
- Retourne la matrice d'attention complète (N×N, triangulaire).

#### Application du MLP (`POST /api/layers/mlp`)
- Pour chaque token $i$ :
  - $h_i = \max(0, W_{ff1}^{(l)} \cdot v_i)$ (ReLU)
  - $v_i' = W_{ff2}^{(l)} \cdot h_i$
  - $v_i'' = \text{normalize}(v_i' + v_i)$ (skip connection + normalisation L2)
- Les vecteurs transformés $v_i''$ remplacent les vecteurs courants pour le layer suivant.
- $W_{ff1}^{(l)}$ est 256×64, $W_{ff2}^{(l)}$ est 64×256, fixes (seed = 100 + l).
- Retourne une version légèrement modifiée de la matrice d'attention (variation ±5-10%) pour l'effet visuel.

---

## 6. Étape 4 — Génération de la sortie

### 6.1 Objectif pédagogique

Montrer que le LLM génère **un token à la fois**, de manière itérative. À chaque itération :
1. Le modèle utilise la matrice d'attention finale (après tous les layers) pour calculer des probabilités.
2. Un token est choisi par sampling pondéré.
3. Ce token est ajouté au contexte — la matrice grandit d'une ligne et d'une colonne.
4. En théorie, tous les layers doivent être recalculés pour le nouveau token. En pratique, le **KV cache** permet de ne recalculer que l'attention du nouveau token.

L'objectif est de montrer que la réponse "apparaît mot par mot" (comme dans ChatGPT), que le modèle ne "sait pas" à l'avance ce qu'il va dire, et que la matrice d'attention évolue à chaque token généré.

### 6.2 Layout de la page

```
┌─────────────────────────────────────────────────────────────────────┐
│ [ 1. Tokenization ] [ 2. Attention ] [ 3. Layers ] [ 4. Output ● ] │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Colonne gauche (55%)              │ Colonne droite (45%)           │
│  ┌──────────────────────────────┐  │ ┌────────────────────────────┐ │
│  │                              │  │ │                            │ │
│  │  Matrice d'attention N×N     │  │ │  [ Générer un token ]      │ │
│  │  (heatmap, triangulaire)     │  │ │                            │ │
│  │  ~500×500px                  │  │ │  Candidats :               │ │
│  │                              │  │ │  ┌────────────────────┐    │ │
│  │  La matrice GRANDIT à chaque │  │ │  │ "est"  45% ████▓   │    │ │
│  │  token généré :              │  │ │  │ "se"   30% ███▒    │    │ │
│  │  N×N → (N+1)×(N+1)          │  │ │  │ "va"   20% ██░     │    │ │
│  │                              │  │ │  │ "le"    5% █       │    │ │
│  │  La nouvelle ligne/colonne   │  │ │  └────────────────────┘    │ │
│  │  apparaît avec une animation │  │ │                            │ │
│  │                              │  │ │  Token choisi : "est"      │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  ─────────────────────     │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  [ Recalculer (KV cache) ] │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  "En théorie : refaire     │ │
│  │                              │  │ │   tous les layers. En      │ │
│  │                              │  │ │   pratique : le KV cache   │ │
│  │                              │  │ │   réutilise les calculs    │ │
│  │                              │  │ │   précédents."             │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  ─────────────────────     │ │
│  │                              │  │ │                            │ │
│  │                              │  │ │  Texte généré :            │ │
│  │                              │  │ │  ┌────────────────────┐    │ │
│  │                              │  │ │  │ Ceci est une       │    │ │
│  │                              │  │ │  │ démo pipo.         │    │ │
│  │                              │  │ │  │ Bonjour tout le    │    │ │
│  │                              │  │ │  │ monde!             │    │ │
│  │                              │  │ │  └────────────────────┘    │ │
│  └──────────────────────────────┘  │ └────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

### 6.3 Comportement détaillé

#### Matrice d'attention (colonne gauche)
- Reprend la matrice d'attention issue de l'étape 3 (après tous les layers).
- À chaque token généré, elle **grandit** : passe de N×N à (N+1)×(N+1), (N+2)×(N+2), etc.
- La nouvelle ligne et colonne apparaissent avec une **animation de "flash"** pour attirer l'œil.
- La taille des cellules est recalculée : `cell_size = min(10, floor(640 / N_courant))`.
- Visuellement, on voit la matrice "grossir" petit à petit — effet pédagogique fort.

#### Bouton "Générer un token"
- Appel backend : `POST /api/generate/token`.
- Le backend utilise la dernière ligne de la matrice d'attention pour produire des probabilités.
- **Affichage des candidats** : 4 lignes, chacune avec :
  - Le texte du token entre guillemets.
  - Son pourcentage de probabilité.
  - Une barre de progression horizontale proportionnelle.
  - Le token choisi (par sampling pondéré) est mis en évidence (fond vert).
- **Texte de sortie** : le token choisi est ajouté au champ texte de sortie. Le texte grandit token par token, simulant l'effet "streaming".

#### Bouton "Recalculer (KV cache)"
- Après qu'un token a été généré, la matrice doit être mise à jour pour intégrer le nouveau token.
- Au clic, le backend applique une **variation aléatoire légère** (±10% max sur chaque valeur de la matrice) + calcule la nouvelle ligne d'attention pour le token ajouté.
- Animation de transition sur la matrice.
- Le présentateur explique à l'oral : *"En théorie, il faudrait recommencer tous les layers depuis le début. Mais grâce au KV cache, qui stocke les clés (K) et valeurs (V) de chaque layer, on ne recalcule que ce qui concerne le nouveau token. C'est pour ça que la génération est rapide."*

#### Flux de génération
Le cycle pour chaque token est :
1. Cliquer "Générer un token" → candidats affichés, token choisi, texte mis à jour.
2. La matrice grandit d'une ligne/colonne (nouvelle ligne = attention du nouveau token).
3. Cliquer "Recalculer (KV cache)" → la matrice est légèrement ajustée.
4. Recommencer.

En option, un bouton **"Auto-générer"** peut enchaîner tout le flux automatiquement avec un délai de ~500ms entre chaque token, pour produire la phrase complète avec un effet dramatique.

#### Sortie forcée pour la démo
- Le backend est paramétré pour que la séquence complète produise **"Ceci est une démo pipo. Bonjour tout le monde!"**.
- La probabilité du token "correct" est toujours la plus haute (mais pas 100%).
- Les 3 tokens alternatifs sont réels (issus du vocabulaire) et plausibles.

### 6.4 Calcul côté backend

#### Génération d'un token (`POST /api/generate/token`)
- À partir de la dernière ligne de la matrice d'attention, calculer un vecteur de scores :
  - $\text{logits} = A[\text{last},:] \cdot W_{out} \cdot E^T$
  - Où $W_{out}$ = matrice de projection 64×64 (fixe, seed), $E$ = embeddings des tokens candidats.
- Pré-sélectionner ~100 tokens candidats (tokens de la sortie cible + tokens aléatoires plausibles).
- Appliquer softmax, retourner les 4 meilleurs avec leurs probabilités.
- Sampling pondéré (`random.choices`) pour choisir.
- **Biais** : +2.0 sur les logits des tokens de la sortie cible.

#### Recalcul avec KV cache (`POST /api/generate/recalculate`)
- Ajoute une ligne et une colonne à la matrice pour le token généré.
- Nouvelle ligne : attention du nouveau token vers tous les tokens précédents (dot-product embedding + softmax, masque causal).
- Variation aléatoire ±10% sur les valeurs existantes de la matrice (simulation de l'impact des layers sans les refaire).
- Retourne la matrice agrandie.

---

## 7. Architecture technique

### 7.1 Stack

| Composant | Choix | Justification |
|-----------|-------|---------------|
| Backend | **Python 3.11+ / FastAPI** | Écosystème ML, numpy natif, async, simple |
| Tokenization | **`tokenizers` (HuggingFace)** | Charge un vocab.json natif, très rapide, pas de dépendance lourde |
| Calcul matriciel | **numpy** | Dot-product, softmax, génération de matrices aléatoires — tout est natif |
| Frontend | **HTML + CSS + JS vanilla** | Pas de framework. Un seul fichier HTML, un fichier JS, un fichier CSS |
| Visualisation heatmap | **HTML `<canvas>`** | Performant pour les matrices N×N dynamiques, transitions fluides |
| Communication | **fetch API → JSON** | Endpoints REST simples |

### 7.2 Structure de fichiers

```
visual-llm/
├── server/
│   ├── main.py              # FastAPI app, routes, startup, état session
│   ├── tokenizer_service.py # Chargement vocab.json, tokenization
│   ├── embedding_service.py # Calcul des embeddings (déterministe)
│   ├── attention_service.py # Matrice d'attention, masque causal
│   ├── layers_service.py    # Layers : recalcul attention + MLP
│   ├── generation_service.py # Génération de tokens, sampling
│   └── requirements.txt     # fastapi, uvicorn, tokenizers, numpy
├── static/
│   ├── index.html           # Page unique avec 4 onglets
│   ├── css/
│   │   └── style.css
│   └── js/
│       ├── app.js           # Logique principale, navigation onglets, état partagé
│       ├── tokenizer-view.js # Onglet 1 : rendu tokens + embedding
│       ├── attention-view.js # Onglet 2 : matrice d'attention canvas (dynamique)
│       ├── layers-view.js   # Onglet 3 : boutons attention/MLP + matrice
│       └── output-view.js   # Onglet 4 : génération + matrice qui grandit
└── data/
    └── vocab.json           # Vocabulaire Qwen3.5-4B (~6Mo)
```

### 7.3 Endpoints API

Le backend maintient un **état en mémoire** (session unique, pas de multi-utilisateurs — c'est une démo live). Chaque endpoint modifie l'état côté serveur et retourne les données nécessaires au rendu.

| Endpoint | Méthode | Description | Sortie |
|----------|---------|-------------|--------|
| `/api/tokenize` | POST | Tokenize le texte, calcule les embeddings | `{tokens: [{id, text, embedding}]}` |
| `/api/attention/step` | POST | Calcule la ligne d'attention pour le token suivant (masque causal) | `{row: float[], cursor: int, matrix_size: int}` |
| `/api/attention/all` | POST | Calcule la matrice d'attention complète (layer 1) | `{matrix: float[][], size: int}` |
| `/api/layers/attention` | POST | Recalcule la matrice d'attention avec les poids du layer courant | `{matrix: float[][], layer: int}` |
| `/api/layers/mlp` | POST | Applique le MLP, incrémente le layer | `{matrix: float[][], layer: int, total_layers: int}` |
| `/api/generate/token` | POST | Génère le prochain token (sampling + candidats) | `{candidates: [{id, text, prob}], chosen: {id, text}}` |
| `/api/generate/recalculate` | POST | Agrandit la matrice + variation KV cache | `{matrix: float[][], size: int}` |
| `/api/reset` | POST | Remet l'état à zéro | `{ok: true}` |

### 7.4 État serveur (session en mémoire)

```python
class SessionState:
    tokens: list[dict]          # [{id, text, embedding}]
    token_vectors: np.ndarray   # Vecteurs courants (transformés par layers), shape (N, 64)
    attention_matrix: np.ndarray # Matrice N×N courante
    current_layer: int          # Layer en cours (0 à max_layers-1)
    max_layers: int = 6         # Nombre de layers prégénérés
    generated_tokens: list[int] # Tokens de sortie déjà générés
    target_output: list[int]    # IDs des tokens de "Ceci est une démo pipo..."
    weights: dict               # Poids prégénérés pour chaque layer (Wq, Wk, Wff1, Wff2)
```

### 7.5 Embedding : implémentation

L'embedding utilise une fonction déterministe qui produit un vecteur de taille 64 pour chaque token ID :

```python
def embed(token_id: int, dim: int = 64) -> np.ndarray:
    """Embedding déterministe basé sur des sinusoïdes."""
    positions = np.arange(dim, dtype=np.float32)
    freqs = token_id * np.pi / (10000 ** (2 * positions / dim))
    embedding = np.sin(freqs)
    embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
    return embedding
```

### 7.6 Contraintes d'affichage (1080p)

| Élément | Taille maximale | Notes |
|---------|----------------|-------|
| Conteneur principal | 1400×900px | Centré, padding 20px |
| Tabs | 100% largeur, 48px hauteur | Font 14px, 4 onglets |
| Textarea (onglet 1) | 900×200px max | Scroll interne au-delà |
| Zone tokens | 900×150px max | Scroll interne si beaucoup de tokens |
| Panneau embedding | 900×60px | Heatmap horizontale compacte |
| Matrice d'attention | **640×640px max** | `cell_size = min(10, floor(640/N))` |
| Layout onglets 3 & 4 | 2 colonnes : 55% / 45% | Matrice à gauche ~500px, contrôles à droite |
| Barre candidats | 350×30px par candidat | Barre de progression + texte |
| Zone texte généré | 350×120px | Scroll interne si nécessaire |

### 7.7 Palette de couleurs

| Usage | Couleur | Code |
|-------|---------|------|
| Fond de page | Blanc cassé | `#fafafa` |
| Tokens (fond) | HSL dynamique | `hsl(hash(text) % 360, 80%, 85%)` |
| Token curseur (actif) | Bordure bleue | `#2196f3`, 3px solid |
| Token grisé | Opacité réduite | `opacity: 0.4` |
| Heatmap — masqué (causal) | Gris foncé | `#d0d0d0` |
| Heatmap — non calculé | Blanc | `#ffffff` |
| Heatmap — min (poids faible) | Blanc | `#ffffff` |
| Heatmap — max (poids fort) | Rouge vif | `#ff0000` |
| Heatmap — intermédiaire | Dégradé linéaire | blanc → orange → rouge |
| Candidat choisi | Fond vert clair | `#e8f5e9` |
| Bouton principal | Bleu | `#1976d2` |
| Texte généré | Fond jaune pâle | `#fff9c4` |
| Nouvelle cellule (flash) | Jaune vif | `#ffeb3b` (200ms transition) |

### 7.8 Notes d'implémentation

- **Pas de dépendance à un vrai LLM** : tout est simulé avec numpy + des poids aléatoires fixes (seed déterministe).
- **Pas de base de données** : état en mémoire côté serveur, session unique.
- **Pas de framework CSS** : CSS vanilla, pas de bootstrap ni tailwind.
- **Pas de framework JS** : vanilla JS, fetch API, pas de React/Vue/Angular.
- **Démarrage** : `uvicorn server.main:app --reload --port 8000`, puis ouvrir `http://localhost:8000`.
- **Sérialisation des matrices** : les matrices numpy sont sérialisées en listes de listes JSON. La taille varie dynamiquement (N×N).
- **Seed** : utiliser `numpy.random.default_rng(seed=42)` pour toutes les matrices de poids. Seeds différentes par layer : seed = 42 + layer_index pour Wq/Wk, seed = 100 + layer_index pour Wff1/Wff2.
- **Matrice triangulaire** : le masque causal s'applique à chaque calcul d'attention, à chaque layer. Les valeurs au-dessus de la diagonale sont toujours $-\infty$ avant softmax → 0 après.
- **Performance** : pour N ≤ 128, les calculs numpy sont instantanés. Au-delà, avertir l'utilisateur.

---

## 8. Scénario de démo prévu

Le présentateur suit ce déroulé pendant le talk :

1. **Onglet 1 — Tokenization** : colle un texte court (ex: *"Gandalf le gris devient blanc"*), tokenise, montre les tokens colorés, survole pour voir les IDs et embeddings. Puis colle le même texte avec une faute (*"Gnadalf"*) et montre l'explosion du nombre de tokens. Montre aussi la différence FR/EN.

2. **Onglet 2 — Attention (Layer 1)** : clique "Token suivant" quelques fois pour montrer le triangle se remplir progressivement. Fait remarquer la forme triangulaire : *"Le modèle ne peut pas voir le futur, il ne regarde que ce qui précède."* Montre que la première ligne a un seul poids (1.0) et que les lignes suivantes se diluent. Clique "Appliquer tout" pour montrer la matrice complète. Commente : *"Imaginez avec tout le Seigneur des Anneaux en entrée — la matrice serait gigantesque et l'attention très diffuse."*

3. **Onglet 3 — Layers** : clique "Recalculer Attention" et montre que les valeurs de la matrice changent (nouveaux poids Q, K). Clique "Appliquer MLP" et montre une légère variation. Répète 2-3 fois. Explique : *"Chaque layer est comme un expert qui relit le texte et affine sa compréhension. Mistral 7B a 32 layers, GPT-4 en a 120+."*

4. **Onglet 4 — Génération** : génère les tokens un par un, montre les candidats et leurs probabilités. Fait remarquer que la matrice **grandit** à chaque token généré. Clique "Recalculer" et mentionne le KV cache : *"En pratique, le modèle ne recalcule pas tout — il cache les résultats intermédiaires."* Montre le texte qui apparaît progressivement. Fait le parallèle avec le streaming de ChatGPT/Copilot.
