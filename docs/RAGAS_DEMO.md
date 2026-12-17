# Démo RAGAS — LegalEase

## Chnoua naamlou?

Naatiw nafs les questions lel trois versions: **E0** tlawej b dense embeddings,
**E1** tzid BM25, w **E2** tzid réécriture, reranking w compression. Kolhom
yestaamlou nafs corpus, modèle de réponse w juge. Naamlou 16 questions fixes
en premier; hedhi démo diagnostique, moch échantillon représentatif.

RAGAS yhasseb **faithfulness** (est-ce que la réponse suit les passages),
**answer relevancy** (est-ce qu'elle répond à la question), **context precision**
(pertinence des passages) w **context recall** (couverture de la réponse de
référence). Zeda nqissou temps de recherche, génération w réponse complète.
Ces scores automatisés ne prouvent pas la justesse juridique: les références et
les sources doivent être vérifiées par une personne compétente.

## Lancer la démo

1. Ouvrir [le notebook dans Colab](https://colab.research.google.com/github/Mohamed-G11/leagal-ease/blob/feat/corpus-drift/LegalEase_Final_Validation.ipynb).
2. Choisir **Runtime → Change runtime type → GPU**. Dans Secrets, créer et
   autoriser `GROQ_API_KEY`, `DAGSHUB_USERNAME` et `DAGSHUB_TOKEN`. Le token
   DagsHub doit accéder au stockage DVC et à l'expérience MLflow du projet.
3. Sélectionner **Runtime → Run all**. Garder la session ouverte. Le notebook
   clone la branche, installe les dépendances, télécharge les données, démarre
   Qdrant isolé, indexe les PDF une fois avec BGE-M3 et lance E0, E1 puis E2.
4. Montrer le tableau et les graphiques, puis le run dans l'expérience DagsHub
   MLflow `legalease-rag`. Télécharger le ZIP proposé. Il contient des réponses
   et des passages: vérifier son contenu avant de le partager.

Le tableau utilise uniquement les mêmes questions notées sur les trois systèmes.
Comparer `complete_or_excluded` à `expected_cases`: si les nombres diffèrent,
les résultats sont **partiels**. `paired_scored_cases` indique combien de
questions entrent dans la moyenne commune. Les questions sans réponse de
référence utilisable sont exclues des scores; leur abstention demande une revue
séparée. Si Groq atteint son quota, attendre son renouvellement et relancer la
cellule d'évaluation dans la même session; les checkpoints reprennent le travail.
Relancer ensuite les cellules de comparaison, MLflow et téléchargement.

Pour les 100 questions après la démo, modifier `IDS_FILE` en
`ROOT / "experiments/E1_hybrid_rag/all_ids.json"` et choisir un nouveau
`OUTPUT_PREFIX`, puis relancer à partir de cette cellule. Le temps et le quota
nécessaires peuvent être considérables. Le runtime Colab est temporaire: un
nouveau runtime impose un nouvel index et ne récupère pas automatiquement les
checkpoints téléchargés.

## Présentation orale

« Houni nafs les questions w nafs les documents pour E0, E1 et E2. Nchoufou
qualité de la réponse, qualité des passages w temps de réponse. Les moyennes
comparent uniquement les mêmes questions effectivement notées. Si l'exécution
est partielle, nqoulou clairement le nombre de cas et ma nclaimiwch résultat
complet. Les scores RAGAS sont une aide, pas une validation juridique. »
