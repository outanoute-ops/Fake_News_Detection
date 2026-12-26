# Fake News Detection Using NLP and Machine Learning

> Projet universitaire — Sciences des Données | 2026–2027  
> Équipe : 2 étudiants

## 1. Présentation
Ce projet étudie la classification automatique d'articles d'actualité en français à partir du texte (`post`). Le système apprend à prédire la variable `fake` à l'aide de trois modèles de Machine Learning et d'une représentation TF-IDF.

**Problématique :** comment exploiter le texte d'un article pour prédire automatiquement son étiquette dans le corpus ?

> **Transparence sur les labels :** les CSV contiennent `fake` avec les valeurs 0 et 1. Ce README suppose provisoirement `1 = Fake News` et `0 = Real News`. Cette correspondance doit être confirmée avec la documentation de la source originale. Une prédiction ne constitue pas une vérification factuelle.

## 2. Étape 1 — Objectifs et Charte de Projet
### Objectifs de recherche
- Comprendre la structure et la qualité des données.
- Nettoyer les textes français.
- Explorer la distribution des classes et les caractéristiques des articles.
- Transformer les textes en vecteurs TF-IDF.
- Entraîner et comparer trois classifieurs.
- Évaluer le meilleur modèle sur le jeu de test fourni.

### Périmètre
Classification binaire à partir de `post`. La colonne `media` est examinée mais non utilisée car elle vaut `unknown` dans toutes les lignes observées.

### Ressources et contraintes
Python, Anaconda, Jupyter Notebook, pandas, NumPy, Matplotlib, Seaborn et scikit-learn. Durée prévue : quatre jours. Équipe : deux étudiants.

### Parties prenantes et rôles
- Étudiant 1 : récupération, nettoyage, EDA.
- Étudiant 2 : vectorisation, modélisation, évaluation.
- Les deux : interprétation, documentation et présentation.
- Enseignante : encadrement et évaluation.

## 3. Étape 2 — Récupération des données
Deux fichiers CSV séparés par `;` ont été fournis :
| Fichier | Dimensions observées | Colonnes |
|---|---:|---|
| `train.csv` | 6 645 × 3 | `media`, `post`, `fake` |
| `test.csv` | 2 849 × 3 | `media`, `post`, `fake` |

- `post` : texte de l'article en français.
- `fake` : variable cible binaire (0 ou 1).
- `media` : source/média ; valeur observée `unknown` dans tous les enregistrements.

Les données sont principalement non structurées (texte), accompagnées de colonnes tabulaires. Les dimensions et valeurs sont celles constatées à l'inspection des fichiers fournis.

## 4. Étape 3 — Nettoyage, intégration et transformation
Le notebook :
1. lit les CSV avec le séparateur `;` ;
2. vérifie les colonnes, types, valeurs manquantes et doublons ;
3. convertit la cible en entier ;
4. retire les textes vides et les doublons internes ;
5. normalise légèrement les textes (minuscules, URL et espaces) ;
6. conserve train et test séparés pour éviter la fuite de données.

La colonne `media` n'est pas utilisée pour l'apprentissage, puisqu'elle est constante (`unknown`). Le vectoriseur TF-IDF est ajusté dans un pipeline sur les données d'entraînement uniquement.

## 5. Étape 4 — Analyse exploratoire (EDA)
Le notebook produit :
- la distribution des classes ;
- la distribution de la longueur des articles ;
- les statistiques descriptives de longueur ;
- les 20 mots les plus fréquents.

Les graphiques doivent être interprétés prudemment : une fréquence de mots ou un style rédactionnel ne démontre pas la véracité d'une affirmation.

## 6. Étape 5 — Construction des modèles
### Représentation
`TfidfVectorizer` avec unigrammes et bigrammes (`ngram_range=(1,2)`), `max_features=100000`, `min_df=2`, `max_df=0.98` et `sublinear_tf=True`.

### Modèles comparés
1. **Multinomial Naive Bayes** — classifieur probabiliste, rapide et adapté aux représentations textuelles non négatives.
2. **Logistic Regression** — classifieur linéaire qui estime la probabilité d'appartenance à une classe.
3. **Linear SVM (LinearSVC)** — recherche une frontière séparatrice avec une marge élevée, adapté aux vecteurs textuels de grande dimension.

### Protocole d'évaluation
- Division stratifiée de `train.csv` en apprentissage (80 %) et validation (20 %).
- Comparaison des trois modèles sur validation.
- Sélection selon le F1-score macro.
- Réentraînement du modèle sélectionné sur tout `train.csv`.
- Évaluation finale sur `test.csv`.

Métriques : Accuracy, Precision macro, Recall macro, F1 macro, rapport par classe et matrice de confusion. Les scores seront produits à l'exécution du notebook et ne sont pas préremplis.

## 7. Étape 6 — Présentation et application
Les résultats sont présentés sous forme de tableaux et graphiques. Une fonction `predict_news()` illustre la prédiction d'un texte saisi. Cette prédiction correspond à l'étiquette apprise, pas à une vérification indépendante des faits.

## 8. Architecture du projet

L'organisation du projet est présentée selon l'arborescence suivante :

```text
Fake_News_Detection/
│
├── data/
│   ├── train.csv
│   └── test.csv
│
├── notebooks/
│   └── Fake_News_Detection.ipynb
│
├── models/
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

### Description des fichiers et des dossiers

| Élément | Description |
|---|---|
| `data/` | Contient les jeux de données utilisés pour le projet. |
| `data/train.csv` | Dataset destiné à l'entraînement et à la validation des modèles. |
| `data/test.csv` | Dataset réservé à l'évaluation finale du modèle sélectionné. |
| `notebooks/` | Contient le Notebook Jupyter regroupant les étapes d'analyse et de modélisation. |
| `notebooks/Fake_News_Detection.ipynb` | Notebook principal : exploration, nettoyage, EDA, TF-IDF, entraînement et évaluation des modèles. |
| `models/` | Dossier destiné à contenir les modèles entraînés et les objets de prétraitement sauvegardés. |
| `app.py` | Fichier prévu pour une éventuelle application de prédiction à partir d'un texte saisi par l'utilisateur. |
| `requirements.txt` | Liste des bibliothèques Python nécessaires à l'exécution du projet. |
| `README.md` | Documentation générale du projet. |

**Remarque :** `models/` et `app.py` représentent les emplacements prévus dans l'architecture cible. Ils doivent être créés et complétés lorsque la sauvegarde du modèle et l'application seront effectivement implémentées. Le Notebook reste le point d'entrée principal de la version actuelle du projet.

## 9. Installation
Avec Anaconda Prompt :
```bash
conda create -n fake-news python=3.11 -y
conda activate fake-news
python -m pip install -r requirements.txt
jupyter notebook
```
Ouvrir `notebooks/Fake_News_Detection.ipynb` et exécuter les cellules dans l'ordre.

## 10. Bibliothèques
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- jupyter

## 11. Limites
- La source originale et la signification officielle des labels doivent être documentées.
- `media` est inutilisable comme variable prédictive dans les fichiers observés car sa valeur est constante.
- Le corpus peut contenir des biais de source, de période ou d'annotation.
- Un modèle peut apprendre des indices stylistiques ou lexicaux plutôt que la véracité.
- Les performances sur ce test ne garantissent pas la généralisation à des actualités récentes ou à d'autres sources.

## 12. Perspectives
- Confirmer la provenance et le codage des labels.
- Tester sur des données externes plus récentes.
- Optimiser les hyperparamètres avec validation croisée.
- Comparer TF-IDF à des représentations contextualisées comme CamemBERT.
- Développer une interface web et ajouter des méthodes d'explicabilité.

## 13. Conclusion
Le projet met en œuvre les six étapes du processus de Data Science pour une classification de textes français. Trois modèles sont comparés dans un protocole commun. Les conclusions définitives seront rédigées après exécution complète du notebook et analyse des résultats réels.

## 14. Informations académiques
- Module : Sciences des Données
- Projet : Fake News Detection
- Membres : Étudiant 1 à compléter ; Étudiant 2 à compléter
- Enseignante : à compléter
- Année : 2026–2027
