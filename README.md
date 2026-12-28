# Titanic — Week 2: Data Cleaning & Feature Engineering

Week 2 of a Titanic learning series. Building on Week 1's exploration, this project
turns the raw dataset into a modeling-ready frame.

## Files

| Path | Purpose |
|---|---|
| `titanic_week2.ipynb` | The Week 2 notebook: cleaning strategy, `clean_data(df)`, feature engineering, encoding, outlier handling, Week 1 groupby re-checks, stretch-goal age buckets, and the CSV round-trip check. |
| `data/titanic.csv` | Raw Titanic training data (891 rows × 12 columns). |
| `data/titanic_clean.csv` | Cleaned + encoded output (891 rows × 17 columns, all numeric, zero missing values) for Week 3. |
| `verify_week2.py` | Runs every notebook code cell headlessly and asserts the assignment's "Done When" criteria. |
| `exec_notebook.py` | Re-executes the notebook in place so outputs and charts stay embedded in the `.ipynb` (run before each commit). |
| `extract_charts.py` | Pulls the notebook's embedded charts out to `charts/*.png` for the LinkedIn post. |
| `charts/` | Standalone copies of the notebook's two figures: fare outlier boxplots (before/after capping) and survival rate by age group. |

## What the notebook does

- **Missing values** — `Age` filled with the median of the passenger's `(Pclass, Sex)` group (robust to skew, group-aware), `Embarked` filled with the mode, `Cabin` (77% missing) dropped in favor of a `has_cabin` flag.
- **`clean_data(df)`** — all cleaning happens inside a function that returns a copy, so the raw frame stays untouched.
- **New features** — `family_size` (`SibSp + Parch + 1`), `is_alone`, `has_cabin`, and `age_group`/`age_group_code` (child/teen/adult/senior buckets via `pd.cut`).
- **Encoding** — `pd.get_dummies` one-hot encodes `Sex`, `Embarked`, and `age_group` (`drop_first=True`); every output column is numeric.
- **Fare outliers** — boxplot before/after capping at the 99th percentile; extreme fares are capped (not deleted) because they are genuine purchases.
- **Sanity re-check** — Week 1 groupbys rerun on cleaned data: survival by sex (women ≈ 74%, men ≈ 19%) and class (1st ≈ 63%, 3rd ≈ 24%) reproduce exactly; fare medians by class are unchanged after the cap.

## Run it

```bash
py -3 verify_week2.py   # executes all notebook cells and asserts the checks
```

Or open `titanic_week2.ipynb` in Jupyter/Colab/Kaggle and run all cells.
