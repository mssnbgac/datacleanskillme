# Titanic — Weeks 2 & 3: Data Cleaning → First ML Model

A Titanic learning-series repository. Week 2 turned the raw dataset into a
modeling-ready frame; Week 3 trains and evaluates survival classifiers on it
with the standard scikit-learn workflow.

## Files

| Path | Purpose |
|---|---|
| `titanic_week2.ipynb` | Week 2 notebook: cleaning strategy, `clean_data(df)`, feature engineering, encoding, outlier handling, Week 1 groupby re-checks, stretch-goal age buckets, and the CSV round-trip check. |
| `titanic_week3.ipynb` | Week 3 notebook: leakage-aware train/test split, logistic regression vs random forest, accuracy/precision/recall + confusion matrices, feature importances, `joblib` model persistence, and a `GridSearchCV` stretch tuning. |
| `data/titanic.csv` | Raw Titanic training data (891 rows × 12 columns). |
| `data/titanic_clean.csv` | Cleaned + encoded output (891 rows × 17 columns, all numeric, zero missing values). |
| `models/best_model.joblib` | The better-performing Week 3 model, saved with `joblib.dump`; reloads and predicts identically. |
| `metrics_week3.json` | Machine-readable Week 3 metrics and the chosen best model. |
| `verify_week2.py` | Runs every Week 2 notebook code cell headlessly and asserts that week's "Done When" criteria. |
| `verify_week3.py` | Runs every Week 3 notebook code cell headlessly and asserts that week's "Done When" criteria. |
| `exec_notebook.py` | Re-executes both notebooks in place so outputs and charts stay embedded (run before each commit). |
| `extract_charts.py` | Pulls the Week 2 notebook's embedded charts out to `charts/*.png`; Week 3 charts are saved directly by its cells. |
| `charts/` | Standalone figures: fare outlier boxplots, survival by age group, both confusion matrices, and random-forest feature importances. |

## What the Week 2 notebook does

- **Missing values** — `Age` filled with the median of the passenger's `(Pclass, Sex)` group (robust to skew, group-aware), `Embarked` filled with the mode, `Cabin` (77% missing) dropped in favor of a `has_cabin` flag.
- **`clean_data(df)`** — all cleaning happens inside a function that returns a copy, so the raw frame stays untouched.
- **New features** — `family_size` (`SibSp + Parch + 1`), `is_alone`, `has_cabin`, and `age_group`/`age_group_code` (child/teen/adult/senior buckets via `pd.cut`).
- **Encoding** — `pd.get_dummies` one-hot encodes `Sex`, `Embarked`, and `age_group` (`drop_first=True`); every output column is numeric.
- **Fare outliers** — boxplot before/after capping at the 99th percentile; extreme fares are capped (not deleted) because they are genuine purchases.
- **Sanity re-check** — Week 1 groupbys rerun on cleaned data: survival by sex (women ≈ 74%, men ≈ 19%) and class (1st ≈ 63%, 3rd ≈ 24%) reproduce exactly; fare medians by class are unchanged after the cap.

## What the Week 3 notebook does

- Loads `data/titanic_clean.csv`, drops the `passengerid` identifier, and targets `survived`.
- Splits 80/20 with `train_test_split(test_size=0.2, random_state=42, stratify=y)`; asserts train and test share no rows.
- Fits a scaled `LogisticRegression` via a `Pipeline` (the scaler sees training rows only) and a `RandomForestClassifier(n_estimators=200)` on the same split.
- Reports accuracy, precision, recall and a confusion matrix for both models, with `ConfusionMatrixDisplay` charts saved under `charts/`.
- Ranks features via forest `feature_importances_` and logistic coefficients; prints both.
- Saves the better model with `joblib.dump` to `models/best_model.joblib` (with its feature list) and reloads it with `joblib.load`, asserting identical predictions.
- Stretch: `GridSearchCV` over `n_estimators` × `max_depth` with 5-fold CV on training data only; the tuned forest replaces the saved artifact when it wins.
- Results: on the 179-row held-out test set the **logistic regression wins with 82.7% accuracy and 80.6% precision** (recall 72.5%) against the random forest's 79.9% / 73.9% / 73.9%; `GridSearchCV` (`max_depth=4`, `n_estimators=400`) did not improve the forest's test accuracy, so the scaled logistic regression is the saved artifact. Both models rank `sex_male`, `fare`, `age` and `pclass` as the most influential features, consistent with the Week 1/2 finding that sex and class drove survival.

## Run it

```bash
py -3 -m pip install scikit-learn   # once, if missing
py -3 exec_notebook.py              # execute both notebooks, embedding outputs
py -3 verify_week2.py                # asserts Week 2 checks
py -3 verify_week3.py                # asserts Week 3 checks
```

Or open either notebook in Jupyter/Colab/Kaggle and run all cells.
