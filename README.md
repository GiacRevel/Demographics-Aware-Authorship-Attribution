# Demographics-Aware-Authorship-Attribution
NLP coursework on demographic profiling and authorship attribution in blog posts. A calibrated linear SVM predicts six age and gender classes. The system ranks 100 candidate authors using word and character TF-IDF, writing style and demographic probabilities. Includes error analysis and ranked predictions for the development and held-out test sets.
# Demographics-Aware Authorship Attribution

Natural Language Processing coursework on profiling and ranking the authors of blog posts. The project predicts six combined age-group and gender labels, then tests whether those probabilities help rank 100 known candidate authors. The [coursework report](ECS763P_Report_NLP.pdf) documents the experiments, evaluation, and error analysis.

## Coursework breakdown

### Q1. Demographic profiling

A calibrated linear SVM predicts six demographic classes from 6,000 labelled background posts. The feature set combines word unigrams and bigrams, recurring character 3- and 4-grams, punctuation counts, and stylistic indicators. The evaluation uses ten folds, groups identical texts in the same fold, and fits TF-IDF on each training split. The final classifier is refitted on all background posts and saved for use in Q2.

### Q2. Authorship attribution

The authorship notebook aggregates 3,000 training posts into 100 reference profiles, with 30 posts per author. Each query post is compared with those profiles using cosine similarity over weighted feature blocks. The blocks capture word and character TF-IDF, function-word and punctuation patterns with content words masked, and the six probabilities from Q1. The notebook evaluates 32 configurations on 534 development posts. It selects the lowest mean rank, with Top-1 accuracy as the tiebreaker.

### Q3. Error analysis

The notebook uses confusion matrices, per-author accuracy, and examples of misattributed posts to examine where the model struggles. Some errors reflect shared subject vocabulary across authors. Removing the demographic feature block raised Top-1 accuracy from 61.42% to 61.99% but worsened mean rank from 6.43 to 6.64. This shows why the preferred configuration depends on whether the goal is to put the correct author first or higher in the ranking overall.

### Q4. Final predictions

For the exported demographic labels, the notebook reweights the classifier probabilities by class frequencies in the attribution training data. This improved development micro-F1, while concentrating predictions in the more frequent classes. The author rankings use the original probability vectors. Each export contains a post ID, a demographic prediction, the top-ranked author, and all 100 ranked candidate IDs.

## Results

| Split | Metric | Result |
| --- | --- | ---: |
| Background, 10-fold cross-validation | Demographic micro-F1 | 37.92% |
| Development | Demographic micro-F1 before reweighting | 27.34% |
| Development | Demographic micro-F1 after reweighting | 38.58% |
| Development | Author mean rank (lower is better) | 6.43 |
| Development | Author Top-1 accuracy | 61.42% |
| Development | Author Top-5 accuracy | 79.78% |

The report gives a course baseline mean rank of **17.47**. The held-out test export contains **507 predictions**. Test scores require the hidden labels.

## Files

| File | Contents |
| --- | --- |
| [`Demographic_template.ipynb`](Demographic_template.ipynb) | Q1 training, cross-validation, and model export |
| [`Authorship_Template.ipynb`](Authorship_Template.ipynb) | Q2–Q4 ranking, diagnostics, and prediction export |
| [`ECS763P_Report_NLP.pdf`](ECS763P_Report_NLP.pdf) | Methods, results, and discussion |
| [`attribution_dev_predict.csv`](attribution_dev_predict.csv) | Predictions and rankings for 534 development posts |
| [`attribution_test_predict.csv`](attribution_test_predict.csv) | Predictions and rankings for 507 test posts |

## Run locally

1. Place the notebooks in the repository root. Put the original course data in `handout/`: `background_bloggers.csv`, `attribution_train.csv`, `attribution_dev.csv`, and `attribution_test.csv`.
2. Install the Python packages and launch JupyterLab from the repository root.

   ```bash
   python -m pip install jupyterlab numpy pandas scipy scikit-learn nltk joblib matplotlib jinja2
   python -m jupyterlab
   ```

3. Run `Demographic_template.ipynb` to create `demographic_classifier.pkl`.
4. Run `Authorship_Template.ipynb` to rank candidate authors, display the development diagnostics, and regenerate the prediction CSVs. If the paths point to a different checkout, set `PROJECT_DIR` in the authorship notebook to your repository root.

The demographic labels and author rankings are model estimates on a coursework dataset. Performance varies by class, and the candidate set is fixed.
