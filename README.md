# Adult Income Analysis

Exploratory data analysis and income classification on the Adult (Census Income)
dataset: who earns more than $50K per year, and how well can that be predicted from
demographic, education and employment attributes?

The notebook combines a full EDA report — missing-value analysis, feature
engineering and ten visual analyses — with a Gaussian Naive Bayes classifier,
benchmarked against a majority-class baseline and, in an added comparison section,
Logistic Regression and Random Forest on the same features.

## Notebook

| Notebook | What it does |
|---|---|
| [`notebooks/adult_income_analysis.ipynb`](notebooks/adult_income_analysis.ipynb) | Data cleaning, EDA, stratified train/test split, leakage-free ordinal encoding, GaussianNB model, baseline + confusion matrix + ROC-AUC, and a Logistic Regression / Random Forest comparison |

## Dataset

| File | Shape | Contents |
|---|---|---|
| `data/adult.csv` | 32,561 × 15 | 1994 U.S. Census extract: age, workclass, education, marital status, occupation, relationship, race, sex, capital gain/loss, hours per week, native country, and the binary target `income` (`<=50K` / `>50K`) |

Missing values are encoded as the string `?` (workclass: 1,836; occupation: 1,843;
native country: 583). After cleaning — `Unknown` category for workclass/occupation,
dropping rows with missing native country, grouping country into four regions,
binarizing capital gain/loss, and removing the redundant `education` and sampling
weight `fnlwgt` — 31,978 records remain, of which 24.1% earn more than $50K.

> **Dataset source/licence:** this is the well-known Adult dataset extracted from
> the 1994 U.S. Census Bureau database (commonly distributed via the UCI Machine
> Learning Repository). The file was provided with the project; confirm the exact
> source and licence terms before redistributing the data publicly. If
> redistribution is not permitted, replace `data/` with a download link and keep
> the same filename.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## EDA highlights

- **Class imbalance:** 75.9% earn `<=50K`, 24.1% earn `>50K` — accuracy alone is
  misleading, so precision/recall/F1 and ROC-AUC are reported for the `>50K` class.
- **Missingness is informative:** only ~10% of the `?` workclass/occupation group
  earns `>50K`, versus 24% overall, which is why those rows are kept as `Unknown`.
- **Education and occupation dominate:** the `>50K` share rises monotonically with
  `education.num` (Doctorate/Prof-school above 70%) and is highest for
  Exec-managerial (48.5%) and Prof-specialty (44.8%) occupations.
- **Marital status and capital gains** are strong signals: Married-civ-spouse has by
  far the highest high-earner share, and although only 8.3% report any capital gain,
  that subset is heavily enriched with `>50K` earners.
- **Fairness signal:** about 30.6% of males versus 11.0% of females earn `>50K` in
  this 1994 data — a historical wage gap the models can reproduce (see Limitations).

## Methods

- **Split:** stratified 80/20 train/test split (`random_state=42`), so both subsets
  preserve the 76/24 class balance (25,582 train / 6,396 test records).
- **Encoding:** categorical features are ordinal-encoded, numbered from 0 in
  descending order of their `>50K` rate **computed on the training set only**;
  categories unseen in training receive the next unused code. Sex is mapped
  Male = 1, Female = 0.
- **Scaling:** numeric features (age, education number, hours per week, capital
  gain/loss flags) are standardized with a `StandardScaler` fitted on the training
  set only.
- **Original model:** Gaussian Naive Bayes with priors `[0.75, 0.25]` and
  `var_smoothing=0.1`.
- **Added comparison:** majority-class baseline, plus Logistic Regression
  (`max_iter=1000`) and Random Forest (300 trees), both seeded (`random_state=42`)
  and trained on exactly the same encoded features.

## Key results

Test set: 6,396 records, 24.1% positive (`>50K`). All numbers are from the
executed notebook in this repository.

| Model | Accuracy | Precision (>50K) | Recall (>50K) | F1 (>50K) | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.7594 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| **GaussianNB (original)** | **0.8280** | 0.6312 | **0.6862** | **0.6575** | 0.8783 |
| Logistic Regression | **0.8455** | **0.7290** | 0.5699 | 0.6397 | **0.8974** |
| Random Forest | 0.8347 | 0.6757 | 0.6023 | 0.6369 | 0.8777 |

GaussianNB confusion matrix: `[[4240, 617], [483, 1056]]` (TN, FP, FN, TP).
Logistic Regression is the most accurate overall, but GaussianNB finds more of the
high earners (best recall and F1) — the right choice depends on the relative cost
of a missed high earner versus a false alarm. Every model clearly beats the 75.9%
majority baseline, which finds none of the `>50K` class.

## Repository structure

```
adult-income-analysis/
├── notebooks/
│   └── adult_income_analysis.ipynb   # EDA + modeling, executed top to bottom
├── data/
│   └── adult.csv                     # 32,561 × 15
├── requirements.txt
├── CHANGES.md                        # every fix vs. the original notebook
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook adult_income_analysis.ipynb
```

Run all cells top to bottom; the notebook reads `../data/adult.csv` and needs no
other input. Results are deterministic (fixed seeds).

## Limitations

- **Ordinal encoding** imposes an artificial spacing between categories; one-hot
  encoding or cross-validated target encoding would be cleaner.
- **Country grouping is coarse:** `Americas (non-US)` also contains Canada and
  Outlying-US (Guam/USVI), and every unlisted country falls into `Europe`.
- **Asymmetric missing-value treatment:** `Unknown` category for
  workclass/occupation, but rows with missing native country are dropped.
- **Single split:** evaluation uses one stratified train/test split rather than
  cross-validation, and no hyperparameter tuning or threshold selection is done.
- **Fairness:** sex and race are used as predictors on 1994 census data with a large
  historical wage gap; the models can reproduce those biases. A fairness evaluation
  across sex and race is required before any real-world use, and the $50K threshold
  itself is in 1994 dollars.
