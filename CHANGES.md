# Changes vs. the original notebook

The original notebook (`Ebrahim_Hosseini_Adult_Income.ipynb`) was copied into
`notebooks/adult_income_analysis.ipynb`. The author's code, EDA, structure,
analytical choices and original GaussianNB model are preserved. Only the targeted
fixes and clearly-marked additions below were applied, then the notebook was
executed cleanly top to bottom (62 code cells, execution counts 1–62, no errors,
16 plots).

## Fixes

- **Data path:** absolute Windows path (`C:/Users/Lenovo/Downloads/Csv_Data/adult.csv`)
  replaced with the relative path `../data/adult.csv`; the CSV is in `data/`.
- **Data leakage in categorical encoding (main fix):** the ordinal codes were
  ordered by each category's income rate computed on the **full dataset including
  the test set** (`df2.groupby(...)[\"income\"].mean()`). The ordering is now
  derived from the **training set only** (`y_train.groupby(X_train[...]).mean()`),
  keeping the author's ordinal-encoding approach and explicit mapping dictionaries.
  Two orderings changed as a result: in `marital.status`, Married-AF-spouse now
  precedes Married-civ-spouse; in `occupation`, Armed-Forces moves ahead of
  Adm-clerical/Machine-op-inspct/Farming-fishing. All other orderings were already
  identical. Categories unseen in training now receive the next unused code
  instead of silently becoming `NaN`.
- **Stratified split:** `stratify=y` added to `train_test_split` so the 76/24 class
  balance is preserved in both subsets (test positives: 24.12% before, 24.06%
  after; sizes unchanged at 25,582 / 6,396).
- **Conclusion moved and rewritten:** the conclusion markdown sat *before* the
  modeling cells and said the project was "well-positioned for the modeling stage".
  It now sits after modeling (Section 8) and reports the actual model results,
  limitations and next steps. A short Section 7 heading was added before the
  original GaussianNB cells.
- **Country group renamed:** `Latin-America` contained Canada, Mexico and
  Outlying-US, so it is now `Americas (non-US)` (membership unchanged), with a
  comment noting that every remaining country in this dataset is European and the
  grouping simplification is listed as a limitation. The author's decisions to drop
  native-country `?` rows and keep `Unknown` for workclass/occupation are unchanged
  and now documented as an asymmetric-treatment limitation.
- **Stale/wrong markdown corrected:**
  - Section 6 claimed one-hot encoding; the code uses ordinal encoding. The text
    now describes the actual training-only ordinal encoding and its limitation.
  - Section 4.3 claimed ~15% work more than 60 h/week; the executed data shows
    3.4% (1,086 people), matching Section 4.10. Fixed.
  - The swarm plot title said "full data" but plots a sample of 500. Fixed.
  - Split and imports sections updated for stratification and the added models.
- **Compatibility:** `drop(columns=..., axis=1, inplace=True)` modernized
  (raises on pandas ≥ 3; `inplace` is deprecated) and seaborn `palette` calls given
  `hue`/`legend=False` (deprecated without it). No behavior change.
- Removed the trailing empty cell.

## Additions (clearly marked in the notebook)

- **Section 7.1:** majority-class baseline accuracy, GaussianNB confusion matrix,
  ROC-AUC and ROC curve.
- **Section 7.2:** Logistic Regression and Random Forest (both
  `random_state=42`) trained on the same encoded features, with a results table
  (accuracy, precision, recall, F1, ROC-AUC) including the baseline and the
  original GaussianNB. GaussianNB remains the project's original model.
- Imports for the added models/metrics at the top of the notebook.

## Metric impact

Original notebook (unstratified split, full-data encoding order):
GaussianNB accuracy **0.8219**, positive-class F1 **0.6448** (reported as 0.64).

After fixes (stratified split, training-only encoding order):
GaussianNB accuracy **0.8280**, precision 0.6312, recall 0.6862, F1 **0.6575**,
ROC-AUC 0.8783, confusion matrix `[[4240, 617], [483, 1056]]`.

Attribution, measured by toggling one fix at a time: the leakage fix alone (same
unstratified split) gives accuracy 0.8207 / F1 0.6454 — i.e. the leaked ordering
was barely helping. Stratification alone gives 0.8290 / 0.6634. So most of the
apparent improvement comes from the different (stratified) test set, not from the
encoding change; the honest headline is that the leakage-free pipeline performs
essentially as well as the original.

Added comparison on the same test set: majority baseline accuracy 0.7594;
Logistic Regression 0.8455 accuracy / 0.6397 F1 / 0.8974 ROC-AUC;
Random Forest 0.8347 / 0.6369 / 0.8777.

## Verification

Executed top to bottom in the repo layout in a clean virtual environment
(pandas 3.1.2, scikit-learn 1.10.0, seaborn 0.13.2, matplotlib 3.11.2) with no
errors, no warnings and sequential execution counts 1–62; all 16 plots render.
