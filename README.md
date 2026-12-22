# Fake News Detection Using Natural Language Processing and Machine Learning

[![Python](https://img.shields.io/badge/Python-À%20compléter-blue?logo=python)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![Status](https://img.shields.io/badge/Statut-En%20développement-yellow)](#)

> **Projet universitaire --- Data Science, Natural Language Processing
> (NLP) et Machine Learning**

Ce dépôt est consacré à la conception d'un système de classification
automatique de textes d'actualité visant à distinguer les informations
étiquetées comme **Fake News** de celles étiquetées comme **Real News**,
à partir de leur contenu textuel.

> **Note de transparence :** le seul document disponible au moment de la
> rédaction est le cahier des charges du README. Le Notebook, les
> datasets et les éventuels fichiers de code du projet n'ont pas été
> fournis. Par conséquent, les informations expérimentales, les
> dimensions des données, les colonnes, les bibliothèques effectivement
> utilisées, les modèles entraînés et les scores sont indiqués comme **à
> compléter / à vérifier**. Aucune réalisation non vérifiée n'est
> présentée comme déjà effectuée. Ce README constitue une base
> professionnelle à finaliser après inspection des fichiers du projet.

------------------------------------------------------------------------

## Table des matières

-   [1. Présentation du projet](#1-présentation-du-projet)
-   [2. Problématique](#2-problématique)
-   [3. Objectifs](#3-objectifs)
-   [4. Présentation du dataset](#4-présentation-du-dataset)
-   [5. Technologies et bibliothèques](#5-technologies-et-bibliothèques)
-   [6. Architecture du projet](#6-architecture-du-projet)
-   [7. Méthodologie](#7-méthodologie)
    -   [7.1 Data Understanding](#71-data-understanding)
    -   [7.2 Data Cleaning](#72-data-cleaning)
    -   [7.3 Prétraitement NLP](#73-prétraitement-nlp)
    -   [7.4 Analyse exploratoire](#74-analyse-exploratoire-eda)
    -   [7.5 Extraction des
        caractéristiques](#75-extraction-des-caractéristiques-feature-extraction)
    -   [7.6 Séparation des
        données](#76-séparation-des-données-data-splitting)
    -   [7.7 Entraînement des
        modèles](#77-entraînement-des-modèles-model-training)
    -   [7.8 Évaluation](#78-évaluation-des-modèles-model-evaluation)
    -   [7.9 Comparaison des modèles](#79-comparaison-des-modèles)
    -   [7.10 Optimisation des
        hyperparamètres](#710-optimisation-des-hyperparamètres)
    -   [7.11 Sauvegarde du modèle](#711-sauvegarde-du-modèle)
    -   [7.12 Application de prédiction](#712-application-de-prédiction)
-   [8. Résultats expérimentaux](#8-résultats-expérimentaux)
-   [9. Installation et configuration](#9-installation-et-configuration)
-   [10. Guide d'utilisation](#10-guide-dutilisation)
-   [11. Limites du projet](#11-limites-du-projet)
-   [12. Perspectives d'amélioration](#12-perspectives-damélioration)
-   [13. Conclusion](#13-conclusion)
-   [14. Équipe et informations
    académiques](#14-équipe-et-informations-académiques)

------------------------------------------------------------------------

## 1. Présentation du projet

La diffusion rapide de l'information sur Internet et les réseaux sociaux
facilite le partage de contenus, mais favorise également la circulation
de nouvelles trompeuses ou fabriquées. La détection de ces contenus
représente un enjeu important pour les lecteurs, les plateformes
numériques et les acteurs de l'information.

Le projet **Fake News Detection Using Natural Language Processing and
Machine Learning** porte sur l'étude et la mise en œuvre d'une approche
de classification automatique de textes. Le système vise à apprendre, à
partir d'un ensemble d'articles déjà étiquetés, les caractéristiques
textuelles associées aux deux classes étudiées :

-   **Fake News :** article associé à la classe « fausse information »
    dans le dataset ;
-   **Real News :** article associé à la classe « information réelle »
    dans le dataset.

Le projet s'inscrit dans les domaines suivants :

-   **Data Science :** exploration, préparation et analyse des données ;
-   **Natural Language Processing (NLP) :** traitement automatique des
    textes ;
-   **Machine Learning :** apprentissage de modèles de classification ;
-   **Évaluation expérimentale :** mesure et comparaison des
    performances.

La langue exacte des articles, la source du corpus et la définition
opérationnelle des labels doivent être confirmées à partir des fichiers
fournis.

## 2. Problématique

La problématique étudiée peut être formulée ainsi :

> **Comment exploiter le contenu textuel d'articles d'actualité afin de
> construire un modèle de Machine Learning capable de distinguer
> automatiquement les articles étiquetés Fake News des articles
> étiquetés Real News ?**

Cette tâche comporte plusieurs difficultés : la diversité du
vocabulaire, les différences de longueur entre les articles, les
ambiguïtés linguistiques, la qualité des annotations et la capacité du
modèle à généraliser à des textes provenant de sources différentes.

La solution étudiée repose sur une chaîne de traitement qui peut
comprendre l'exploration des données, le nettoyage des textes, leur
représentation numérique, l'entraînement de classifieurs et l'évaluation
des prédictions. Les opérations effectivement réalisées seront précisées
après vérification du Notebook.

## 3. Objectifs

### 3.1 Objectifs pédagogiques

-   Comprendre les principales étapes d'un projet de classification
    textuelle.
-   Manipuler un dataset avec Python.
-   Découvrir les techniques fondamentales du NLP.
-   Comprendre le principe de la vectorisation des textes.
-   Appliquer des algorithmes de Machine Learning supervisé.
-   Interpréter des métriques d'évaluation et comparer des modèles.
-   Organiser et documenter un projet de Data Science.

### 3.2 Objectifs techniques

1.  Charger et examiner les données disponibles.
2.  Identifier les colonnes, les types, les valeurs manquantes et les
    doublons.
3.  Préparer les données textuelles selon les besoins du corpus.
4.  Transformer les textes en représentations numériques.
5.  Entraîner les algorithmes retenus dans le Notebook.
6.  Évaluer leurs performances sur des données adaptées.
7.  Comparer les résultats et justifier le choix éventuel d'un modèle
    final.
8.  Sauvegarder et réutiliser le modèle si cette fonctionnalité est
    implémentée.
9.  Développer une interface de prédiction uniquement si elle fait
    partie des fichiers du projet.

## 4. Présentation du dataset

### 4.1 Source et description

  Élément                           Information
  --------------------------------- --------------------------------
  Source du dataset                 À compléter après vérification
  Nom du corpus                     À compléter
  Langue des articles               À vérifier dans les données
  Fichier d'entraînement            Nom et chemin à confirmer
  Fichier de test                   Nom et chemin à confirmer
  Nombre de lignes d'entraînement   À calculer
  Nombre de lignes de test          À calculer
  Nombre de colonnes                À vérifier
  Variable cible                    À identifier
  Répartition des classes           À calculer

### 4.2 Description des colonnes

Les noms et significations exacts des colonnes doivent être repris
depuis les fichiers CSV. Le tableau ci-dessous est un emplacement à
renseigner, et non une affirmation sur la structure du dataset.

  -----------------------------------------------------------------------
  Colonne                 Description             Type
  ----------------------- ----------------------- -----------------------
  À identifier            Contenu textuel ou      Texte
                          titre, selon le dataset 

  À identifier            Étiquette de            Catégoriel
                          classification, si      
                          présente                

  Autres colonnes         À documenter selon les  À déterminer
                          fichiers réels          
  -----------------------------------------------------------------------

### 4.3 Labels et codification

Les deux catégories visées sont Fake News et Real News. La
correspondance exacte entre les valeurs présentes dans le dataset et ces
catégories doit être vérifiée avant l'entraînement.

  Valeur observée dans le dataset   Signification
  --------------------------------- ------------------------
  À relever                         Fake News ou Real News
  À relever                         Fake News ou Real News

Il est essentiel de vérifier cette correspondance afin d'éviter une
inversion des classes lors de l'entraînement, de l'évaluation ou de
l'affichage des prédictions.

### 4.4 Distribution des classes

La distribution doit être calculée à partir de la variable cible. Elle
permet de vérifier si les classes sont équilibrées ou si l'une d'elles
est surreprésentée.

**À compléter :** insérer ici le tableau des effectifs et pourcentages,
ainsi que le graphique de distribution obtenu dans le Notebook.

### 4.5 Caractéristiques et limites du corpus

L'interprétation des résultats dépend notamment :

-   de la provenance et de la diversité des articles ;
-   de la période couverte par le corpus ;
-   de la qualité et de la cohérence des annotations ;
-   de la présence éventuelle de doublons entre les ensembles ;
-   de l'équilibre entre les classes ;
-   de la représentativité des données par rapport aux articles
    rencontrés en situation réelle.

Ces éléments doivent être examinés à partir des données disponibles.

## 5. Technologies et bibliothèques

L'environnement de travail annoncé pour le projet repose sur Python,
Anaconda et Jupyter Notebook. La présence et l'utilisation effective des
bibliothèques ci-dessous doivent être confirmées dans le Notebook et, si
disponible, dans le fichier des dépendances.

  -----------------------------------------------------------------------
  Outil / bibliothèque    Rôle potentiel dans le  Statut
                          projet                  
  ----------------------- ----------------------- -----------------------
  Python                  Langage de              Environnement annoncé
                          programmation           

  Anaconda                Gestion de              Environnement annoncé
                          l'environnement Python  
                          et des paquets          

  Jupyter Notebook        Exécution et            Environnement annoncé
                          documentation des       
                          analyses                

  Pandas                  Chargement et           À vérifier
                          manipulation des        
                          tableaux de données     

  NumPy                   Calcul numérique et     À vérifier
                          manipulation de         
                          tableaux                

  Matplotlib              Création de             À vérifier
                          visualisations          

  Seaborn                 Visualisation           À vérifier
                          statistique             

  NLTK                    Outils de traitement    À vérifier
                          automatique du langage  

  Scikit-learn            Vectorisation,          À vérifier
                          apprentissage et        
                          évaluation              

  Joblib                  Sérialisation et        À vérifier
                          sauvegarde d'objets     
                          Python                  

  WordCloud               Génération de nuages de À vérifier
                          mots                    
  -----------------------------------------------------------------------

La liste finale doit contenir uniquement les bibliothèques réellement
utilisées ou nécessaires à l'exécution du projet.

## 6. Architecture du projet

L'arborescence exacte n'a pas encore pu être vérifiée. La structure
suivante est une **proposition d'organisation** ; elle doit être adaptée
aux fichiers réellement présents dans le dépôt.

``` text
Fake_News_Detection/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── notebooks/
│   └── Fake_News_Detection.ipynb
│
├── figures/
│   └── (visualisations exportées, si disponibles)
│
├── models/
│   └── (modèles sauvegardés, si disponibles)
│
├── requirements.txt
├── README.md
└── .gitignore
```

Les dossiers `figures/` et `models/`, ainsi que le fichier
`requirements.txt`, ne doivent être conservés dans cette arborescence
que s'ils existent réellement ou sont créés dans le cadre de
l'organisation du dépôt.

### Description des répertoires proposés

  -----------------------------------------------------------------------
  Élément                             Rôle
  ----------------------------------- -----------------------------------
  `data/`                             Stockage des jeux de données

  `notebooks/`                        Notebooks d'exploration, de
                                      prétraitement et de modélisation

  `figures/`                          Graphiques exportés pour la
                                      documentation

  `models/`                           Modèles et objets de prétraitement
                                      sauvegardés

  `requirements.txt`                  Liste des dépendances Python

  `README.md`                         Documentation du projet

  `.gitignore`                        Fichiers et dossiers exclus du
                                      contrôle de version
  -----------------------------------------------------------------------

## 7. Méthodologie

Cette section décrit les étapes méthodologiques pertinentes pour un
projet de classification de textes. Elle ne signifie pas que chacune de
ces opérations a déjà été exécutée. Les étapes réellement réalisées et
leurs paramètres devront être confirmés à partir du Notebook.

### 7.1 Data Understanding

L'objectif de cette étape est de comprendre la structure et la qualité
des données avant tout traitement.

Les vérifications à documenter sont :

-   chargement des fichiers de données ;
-   affichage des premières et dernières observations ;
-   dimensions des datasets ;
-   noms et types des colonnes ;
-   valeurs manquantes ;
-   lignes dupliquées ;
-   statistiques descriptives pertinentes ;
-   identification de la variable cible et de ses modalités.

**Éléments à renseigner :** commandes utilisées, dimensions observées et
principales conclusions issues du Notebook.

### 7.2 Data Cleaning

Le nettoyage vise à corriger ou écarter les observations qui risquent de
perturber l'analyse.

Selon la structure réelle du corpus, il peut inclure :

-   traitement des valeurs manquantes ;
-   identification et traitement des doublons ;
-   suppression ou traitement des textes vides ;
-   vérification des types de données ;
-   suppression des observations inutilisables ;
-   normalisation des champs textuels lorsque cela est nécessaire.

Chaque suppression ou transformation doit être justifiée. Il convient
également de conserver une trace du nombre de lignes avant et après
nettoyage.

### 7.3 Prétraitement NLP

Le prétraitement transforme les textes bruts en entrées plus adaptées à
l'analyse automatique. Les opérations suivantes sont des techniques
possibles ; seules celles présentes dans le code doivent être indiquées
comme réalisées.

  -----------------------------------------------------------------------
  Technique               Description             Objectif
  ----------------------- ----------------------- -----------------------
  Lowercasing             Conversion des lettres  Réduire les différences
                          en minuscules           dues à la casse

  Tokenization            Découpage du texte en   Faciliter le traitement
                          unités lexicales        des mots

  Suppression des URL     Retrait des liens Web   Éviter que les URL
                                                  dominent certaines
                                                  caractéristiques

  Nettoyage des           Traitement des signes   Réduire le bruit
  caractères              ou caractères non       textuel
                          souhaités               

  Normalisation des       Réduction des espaces   Uniformiser le texte
  espaces                 superflus               

  Stop Words Removal      Suppression éventuelle  Réduire certaines
                          de mots très fréquents  informations peu
                                                  discriminantes

  Stemming                Réduction approximative Regrouper certaines
                          des mots à une racine   variantes
                                                  morphologiques

  Lemmatization           Réduction à la forme    Normaliser les formes
                          lexicale canonique      grammaticales
  -----------------------------------------------------------------------

Le choix du prétraitement dépend de la langue du corpus et de
l'algorithme utilisé. Une suppression trop agressive peut éliminer des
indices utiles à la classification. Les paramètres et bibliothèques
employés doivent être documentés.

### 7.4 Analyse exploratoire (EDA)

L'analyse exploratoire permet de mieux comprendre les données et de
repérer des tendances avant la modélisation.

Les analyses envisageables sont :

-   distribution des classes ;
-   longueur des articles ou des titres ;
-   nombre de mots par article ;
-   fréquence des mots les plus courants ;
-   comparaison du vocabulaire entre les classes ;
-   nuages de mots (WordCloud), si générés ;
-   graphiques de synthèse.

**Figures du projet :** ajouter dans cette section les graphiques
réellement exportés, en indiquant pour chacun le phénomène observé et
une interprétation prudente. Aucun graphique n'étant fourni avec le
document disponible, aucune figure n'est intégrée ici.

Exemple d'insertion d'une figure après son export dans `figures/` :

``` markdown
![Distribution des classes](figures/class_distribution.png)
*Figure 1 — Distribution des classes dans le dataset.*
```

### 7.5 Extraction des caractéristiques (Feature Extraction)

Les algorithmes classiques de Machine Learning ne traitent généralement
pas directement les textes bruts. Une représentation numérique est donc
nécessaire.

#### TF-IDF

La méthode **Term Frequency--Inverse Document Frequency (TF-IDF)**
attribue un poids à un terme en fonction de sa fréquence dans un
document et de sa rareté dans l'ensemble du corpus.

La fréquence du terme peut être représentée par :

\[ TF(t,d) = `\text{fréquence du terme }`{=tex} t
`\text{ dans le document }`{=tex} d \]

Une forme courante de l'Inverse Document Frequency est :

\[ IDF(t) =
`\log`{=tex}`\left`{=tex}(`\frac{N}{DF(t)}`{=tex}`\right`{=tex}) \]

où :

-   \(N\) représente le nombre total de documents ;
-   (DF(t)) représente le nombre de documents contenant le terme (t).

Le poids TF-IDF est alors :

\[ TFIDF(t,d) = TF(t,d) `\times `{=tex}IDF(t) \]

Les implémentations peuvent appliquer des variantes de lissage et de
normalisation. Les paramètres réellement utilisés doivent être relevés
dans le code.

#### Paramètres à documenter

  Paramètre                  Valeur du projet
  -------------------------- ------------------
  Vectoriseur                À confirmer
  `max_features`             À relever
  `ngram_range`              À relever
  `stop_words`               À relever
  `min_df`                   À relever
  `max_df`                   À relever
  Normalisation              À relever
  Dimensions de la matrice   À calculer

La vectorisation TF-IDF peut être pertinente pour la classification
textuelle, car elle donne davantage de poids aux termes caractéristiques
d'un document qu'aux termes très répandus dans le corpus. Elle ne
comprend toutefois pas, à elle seule, le sens global ou la véracité d'un
article.

### 7.6 Séparation des données (Data Splitting)

Les ensembles d'entraînement et de test doivent être utilisés
conformément à leur rôle :

-   **Train :** données utilisées pour ajuster le modèle ;
-   **Test :** données réservées à l'évaluation finale, si elles sont
    indépendantes et correctement constituées ;
-   **Validation :** données ou stratégie de validation utilisées pour
    choisir les paramètres, si prévues.

Si des fichiers `Train` et `Test` distincts sont fournis, il faut
documenter leur utilisation réelle plutôt que supposer une nouvelle
division.

  Élément                   Configuration du projet
  ------------------------- -----------------------------------------
  Fichier Train             À confirmer
  Fichier Test              À confirmer
  Division supplémentaire   À vérifier
  Proportion                À relever si une division est effectuée
  `random_state`            À relever
  Stratification            À vérifier
  Validation croisée        À vérifier

**Prévention du Data Leakage :** les transformations qui apprennent des
statistiques à partir des données, comme l'ajustement d'un vectoriseur,
doivent être ajustées uniquement sur les données d'entraînement. Le jeu
de test ne doit pas influencer le choix des caractéristiques ou des
hyperparamètres. Une approche utilisant un pipeline Scikit-learn peut
aider à sécuriser ces étapes.

### 7.7 Entraînement des modèles (Model Training)

Les algorithmes effectivement entraînés doivent être extraits du
Notebook. Les modèles ci-dessous sont des méthodes courantes en
classification textuelle, mais leur présence dans cette documentation ne
confirme pas qu'ils ont été exécutés dans le projet.

#### Multinomial Naive Bayes

Le classifieur Multinomial Naive Bayes repose sur le théorème de Bayes
et une hypothèse d'indépendance conditionnelle des caractéristiques.

**Intérêt :** - méthode rapide ; - souvent adaptée aux représentations
de textes sous forme de fréquences ou de poids non négatifs ; -
constitue une référence simple pour la classification textuelle.

**Limites :** - hypothèse d'indépendance rarement vérifiée dans le
langage naturel ; - performances dépendantes de la représentation et des
données.

**Paramètres à documenter :** `alpha`, `fit_prior` et les autres
paramètres réellement modifiés.

#### Logistic Regression

La régression logistique estime la probabilité qu'une observation
appartienne à une classe. Elle peut être utilisée pour une
classification binaire à partir de vecteurs TF-IDF.

**Intérêt :** - modèle linéaire efficace sur des données textuelles de
grande dimension ; - possibilité d'examiner les coefficients associés
aux caractéristiques ; - méthode de référence fréquente en
classification.

**Limites :** - dépend de la qualité de la représentation ; - ne
modélise pas directement toutes les relations complexes entre les mots.

**Paramètres à documenter :** `C`, `penalty`, `solver`, `max_iter`,
`class_weight` et les valeurs réellement utilisées.

#### Support Vector Machine (SVM)

Les machines à vecteurs de support cherchent une frontière de décision
qui sépare les classes avec une marge aussi grande que possible. Un SVM
linéaire est souvent utilisé pour des vecteurs textuels de grande
dimension.

**Intérêt :** - adapté aux espaces de caractéristiques nombreux et creux
; - peut offrir de bonnes performances en classification de textes.

**Limites :** - choix des paramètres important ; - interprétation
parfois moins directe qu'un modèle linéaire probabiliste ; - coût
d'entraînement pouvant augmenter selon l'algorithme et le volume de
données.

**Paramètres à documenter :** type de noyau, `C`, `class_weight` et les
paramètres réellement employés.

### 7.8 Évaluation des modèles (Model Evaluation)

L'évaluation doit être effectuée sur des données qui n'ont pas servi à
entraîner le modèle. Pour une classification binaire, les métriques
courantes sont les suivantes.

#### Accuracy

Proportion de prédictions correctes parmi toutes les prédictions :

\[ Accuracy = `\frac{TP + TN}{TP + TN + FP + FN}`{=tex} \]

#### Precision

Proportion de prédictions positives qui sont réellement positives :

\[ Precision = `\frac{TP}{TP + FP}`{=tex} \]

#### Recall

Proportion des observations positives correctement détectées :

\[ Recall = `\frac{TP}{TP + FN}`{=tex} \]

#### F1-Score

Moyenne harmonique de la précision et du rappel :

\[ F1 = 2
`\times `{=tex}`\frac{Precision \times Recall}{Precision + Recall}`{=tex}
\]

Dans ces formules :

-   **TP (True Positive) :** vrais positifs ;
-   **TN (True Negative) :** vrais négatifs ;
-   **FP (False Positive) :** faux positifs ;
-   **FN (False Negative) :** faux négatifs.

La classe considérée comme positive doit être précisée. Dans ce projet,
il est possible de choisir Fake News comme classe positive, mais ce
choix doit correspondre au codage et à la configuration réels de
l'évaluation.

#### Matrice de confusion

La matrice de confusion compare les classes réelles aux classes
prédites. Elle permet d'identifier les types d'erreurs commises par le
classifieur, notamment les fausses nouvelles classées comme réelles et
les informations réelles classées comme fausses.

#### Classification Report

Le rapport de classification présente généralement la précision, le
rappel, le F1-score et le nombre d'observations (*support*) pour chaque
classe, ainsi que des moyennes.

### 7.9 Comparaison des modèles

Les modèles doivent être comparés sur le même protocole d'évaluation. Le
choix du meilleur modèle ne doit pas reposer uniquement sur l'Accuracy,
surtout si les classes sont déséquilibrées.

La comparaison finale devra tenir compte :

-   du F1-score et des métriques par classe ;
-   des faux positifs et faux négatifs ;
-   de la stabilité des résultats ;
-   du temps d'entraînement et de prédiction, si mesuré ;
-   de la capacité de généralisation.

Le modèle final ne peut être désigné qu'après insertion et analyse des
résultats réels.

### 7.10 Optimisation des hyperparamètres

Cette étape doit être mentionnée uniquement si une optimisation a
réellement été exécutée.

Une méthode telle que `GridSearchCV` permet de tester plusieurs
combinaisons de paramètres au moyen d'une validation croisée. Les
informations à documenter sont :

  Élément                        Valeur
  ------------------------------ -------------
  Méthode d'optimisation         À confirmer
  Modèle optimisé                À confirmer
  Paramètres testés              À relever
  Nombre de plis                 À relever
  Métrique de sélection          À relever
  Meilleurs paramètres           À relever
  Meilleur score de validation   À relever

La sélection des paramètres doit être effectuée sans utiliser le jeu de
test final.

### 7.11 Sauvegarde du modèle

La sauvegarde doit être documentée uniquement si elle apparaît dans le
code ou dans les fichiers livrés.

Joblib peut notamment sérialiser un modèle Scikit-learn :

``` python
import joblib

# Exemple à adapter au nom réel du modèle entraîné.
joblib.dump(model, "models/fake_news_model.joblib")
```

Chargement d'un modèle sauvegardé :

``` python
import joblib

model = joblib.load("models/fake_news_model.joblib")
```

Si un vectoriseur TF-IDF est utilisé, il doit également être sauvegardé
avec le modèle, car le texte fourni lors de la prédiction doit être
transformé selon la même représentation apprise à l'entraînement. Le
code ci-dessus est un exemple d'utilisation, et non la preuve qu'une
sauvegarde existe déjà dans le projet.

### 7.12 Application de prédiction

La présence d'une application autonome n'a pas été vérifiée. Si le
projet contient une application, cette section devra préciser :

-   son objectif ;
-   les technologies utilisées ;
-   les entrées attendues de l'utilisateur ;
-   les opérations de prétraitement ;
-   la transformation du texte ;
-   le chargement du modèle ;
-   le résultat affiché ;
-   les commandes nécessaires pour la lancer.

En l'absence d'application dans le dépôt, cette fonctionnalité doit être
présentée comme une perspective d'amélioration et non comme une
réalisation existante.

## 8. Résultats expérimentaux

Les résultats numériques ne sont pas disponibles dans le document
fourni. Le tableau suivant est volontairement laissé à compléter afin de
ne pas présenter de scores fictifs.

  -------------------------------------------------------------------------
  Modèle              Accuracy      Precision         Recall       F1-score
  ------------- -------------- -------------- -------------- --------------
  Multinomial      À compléter    À compléter    À compléter    À compléter
  Naive Bayes                                                

  Logistic         À compléter    À compléter    À compléter    À compléter
  Regression                                                 

  SVM              À compléter    À compléter    À compléter    À compléter
  -------------------------------------------------------------------------

Supprimer les lignes correspondant aux modèles non entraînés et ajouter
les modèles réellement présents dans le Notebook.

### Analyse des résultats

Après exécution des expériences, cette section devra :

1.  identifier le modèle ayant obtenu les meilleurs résultats selon la
    métrique retenue ;
2.  comparer précision et rappel pour chaque classe ;
3.  examiner les matrices de confusion ;
4.  analyser les erreurs de classification ;
5.  expliquer les écarts observés entre les modèles ;
6.  justifier le choix du modèle final, le cas échéant.

Les scores doivent être associés à leur protocole : ensemble
d'évaluation, classe positive, moyenne utilisée (`binary`, `macro`,
`weighted`, etc.) et éventuelle validation croisée.

## 9. Installation et configuration

### 9.1 Prérequis

-   Python, dans une version compatible avec les bibliothèques du projet
    ;
-   Anaconda ou Miniconda ;
-   Jupyter Notebook ou JupyterLab ;
-   les fichiers du projet ;
-   les datasets nécessaires à l'exécution du Notebook.

La version exacte de Python et les versions des dépendances devront être
fixées dans le dépôt pour assurer la reproductibilité.

### 9.2 Récupération du projet

Après publication du dépôt sur GitHub, utiliser :

``` bash
git clone URL_DU_DEPOT
cd Fake_News_Detection
```

Remplacer `URL_DU_DEPOT` par l'adresse réelle du dépôt.

### 9.3 Création de l'environnement Conda

Exemple de création d'un environnement :

``` bash
conda create -n fake-news-detection python=3.11 -y
conda activate fake-news-detection
```

La version `3.11` est une proposition de départ, et non une version
vérifiée pour ce projet. Elle doit être adaptée aux versions réellement
compatibles avec le Notebook et les dépendances.

### 9.4 Installation des bibliothèques

Si un fichier `requirements.txt` complet et vérifié est disponible :

``` bash
python -m pip install -r requirements.txt
```

Sinon, installer uniquement les bibliothèques nécessaires au Notebook
après les avoir identifiées. Exemple de commande indicative :

``` bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter nltk joblib wordcloud
```

Cette commande est une liste indicative de dépendances possibles. Elle
ne constitue pas la liste confirmée des bibliothèques utilisées.

### 9.5 Configuration de NLTK

Si le Notebook utilise des ressources NLTK, les ressources nécessaires
doivent être téléchargées. Exemple :

``` python
import nltk

# Télécharger uniquement les ressources requises par le code.
nltk.download("punkt")
nltk.download("stopwords")
```

Certaines versions de NLTK peuvent nécessiter des ressources
supplémentaires. Il faut vérifier les erreurs éventuelles et les appels
présents dans le Notebook avant de définir la liste finale.

### 9.6 Lancement de Jupyter Notebook

Depuis le répertoire du projet et avec l'environnement activé :

``` bash
jupyter notebook
```

Ouvrir ensuite le Notebook du projet depuis l'interface Jupyter.

## 10. Guide d'utilisation

Le déroulement général attendu est le suivant. Les chemins doivent être
adaptés à l'arborescence réelle du dépôt.

1.  **Récupérer le dépôt** depuis GitHub ou décompresser l'archive du
    projet.
2.  **Créer et activer l'environnement** Conda.
3.  **Installer les dépendances** nécessaires.
4.  **Placer les datasets** dans les répertoires attendus par le
    Notebook.
5.  **Lancer Jupyter Notebook** depuis la racine du projet.
6.  **Ouvrir `Fake_News_Detection.ipynb`**.
7.  **Vérifier les chemins des fichiers** dans les cellules de
    chargement.
8.  **Exécuter les cellules dans l'ordre**, en commençant par
    l'importation et l'exploration.
9.  **Exécuter les étapes de préparation et de vectorisation** selon le
    code du projet.
10. **Entraîner et évaluer les modèles** effectivement implémentés.
11. **Consulter les métriques et visualisations** générées.
12. **Utiliser l'application**, uniquement si une application est
    incluse dans le dépôt.

Pour garantir la reproductibilité, il est recommandé de redémarrer le
noyau et d'exécuter toutes les cellules dans l'ordre avant de publier
les résultats.

## 11. Limites du projet

Un système de classification entraîné sur un corpus donné présente
plusieurs limites potentielles.

### 11.1 Biais et représentativité du dataset

Les données d'entraînement peuvent ne pas représenter toutes les
sources, périodes, catégories d'actualité ou styles rédactionnels. Un
modèle peut apprendre des particularités propres au corpus plutôt que
des caractéristiques généralisables.

### 11.2 Qualité des labels

Les étiquettes constituent la référence utilisée pendant
l'apprentissage. Des annotations incorrectes, ambiguës ou incohérentes
peuvent limiter la qualité du modèle.

### 11.3 Déséquilibre des classes

Une classe majoritaire peut influencer les prédictions et rendre
l'Accuracy trompeuse. Il faut examiner la distribution des classes et
les métriques par catégorie.

### 11.4 Limites du prétraitement

La suppression de mots, de signes ou de certaines expressions peut
retirer des informations utiles. Les choix de prétraitement doivent être
adaptés à la langue et au contenu des articles.

### 11.5 Risque de Data Leakage

La présence de doublons ou l'ajustement du vectoriseur sur des données
de test peuvent conduire à une estimation trop optimiste des
performances. La séparation des données et le pipeline de traitement
doivent être contrôlés.

### 11.6 Généralisation

Un modèle performant sur un jeu de test issu du même corpus peut être
moins fiable sur des articles provenant de sources, de périodes ou de
domaines différents.

### 11.7 La classification n'est pas une vérification factuelle

**Le système ne constitue pas un outil de vérification factuelle
indépendante.** Il apprend des associations statistiques à partir des
exemples et des labels fournis. Une prédiction « Fake News » ou « Real
News » indique la classe estimée par le modèle ; elle ne prouve pas, à
elle seule, qu'une affirmation est vraie ou fausse.

## 12. Perspectives d'amélioration

Plusieurs pistes peuvent être envisagées pour faire évoluer le projet :

-   augmenter la taille et la diversité du dataset ;
-   documenter précisément la provenance et les critères d'annotation ;
-   tester le modèle sur des sources externes et des données plus
    récentes ;
-   améliorer le prétraitement en tenant compte de la langue ;
-   comparer différentes représentations textuelles ;
-   optimiser les hyperparamètres avec une validation rigoureuse ;
-   étudier des modèles avancés de langage, tels que BERT ou, pour un
    corpus français, CamemBERT ;
-   développer une application Web pour faciliter les essais ;
-   ajouter des méthodes d'explicabilité pour identifier les éléments
    ayant influencé une prédiction ;
-   surveiller la dérive des données et réévaluer périodiquement le
    modèle.

Ces propositions sont des perspectives et ne doivent pas être
interprétées comme des fonctionnalités déjà développées.

## 13. Conclusion

Ce projet universitaire porte sur la classification automatique
d'articles d'actualité en deux catégories : Fake News et Real News. Il
mobilise les principes de la Data Science, du traitement automatique du
langage naturel et du Machine Learning afin d'étudier comment des
caractéristiques textuelles peuvent être exploitées pour réaliser une
prédiction.

La démarche complète comprend l'examen du corpus, la préparation des
textes, leur représentation numérique, l'entraînement de modèles et
l'évaluation de leurs performances. La comparaison expérimentale doit
permettre d'identifier les approches les plus adaptées aux données
étudiées, à condition que le protocole d'évaluation soit rigoureux et
reproductible.

Les résultats, les modèles effectivement retenus et les conclusions
définitives devront être intégrés après vérification du Notebook et des
datasets. Enfin, les prédictions d'un classifieur doivent être
interprétées comme des estimations fondées sur les données
d'apprentissage, et non comme une preuve indépendante de la véracité
d'une information.

## 14. Équipe et informations académiques

  -----------------------------------------------------------------------
  Information                         Détail
  ----------------------------------- -----------------------------------
  Intitulé du projet                  Fake News Detection Using Natural
                                      Language Processing and Machine
                                      Learning

  Nombre de membres                   2 étudiants

  Étudiant 1                          À compléter

  Étudiant 2                          À compléter

  Encadrant                           À compléter

  Université                          À compléter

  Faculté / Établissement             À compléter

  Filière                             À compléter

  Module                              Sciences des Données / à confirmer

  Année universitaire                 2026--2027
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Informations à compléter avant publication

Pour transformer ce document en rapport fidèle à l'implémentation, les
éléments suivants doivent être vérifiés et renseignés :

-   [ ] noms exacts et chemins des fichiers Train et Test ;
-   [ ] source, langue, dimensions et colonnes du dataset ;
-   [ ] valeurs réelles des labels et distribution des classes ;
-   [ ] bibliothèques et versions réellement utilisées ;
-   [ ] étapes de nettoyage et de prétraitement présentes dans le
    Notebook ;
-   [ ] paramètres et dimensions de la vectorisation ;
-   [ ] modèles réellement entraînés et leurs paramètres ;
-   [ ] protocole de séparation et d'évaluation ;
-   [ ] scores réels et matrices de confusion ;
-   [ ] optimisation des hyperparamètres, si réalisée ;
-   [ ] fichiers de modèles sauvegardés, si présents ;
-   [ ] application de prédiction, si elle existe ;
-   [ ] arborescence exacte du dépôt ;
-   [ ] noms des étudiants et informations académiques.

**Important :** retirer cette liste de vérification de la version finale
publiée une fois tous les éléments complétés. Ne conserver dans le
README que les fonctionnalités, résultats et fichiers confirmés par le
projet.
