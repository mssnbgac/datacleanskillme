"""Execute every code cell of titanic_week2.ipynb in order, then assert the
Week 2 'Done When' criteria against the resulting namespace."""
import io
import json
import sys
from contextlib import redirect_stdout

import matplotlib
import pandas as pd

matplotlib.use("Agg")

NB = "titanic_week2.ipynb"
log = io.StringIO()

with open(NB, "r", encoding="utf-8") as f:
    nb = json.load(f)

ns = {"__name__": "__main__"}
code_cells = 0
with redirect_stdout(log):
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        code_cells += 1
        src = "".join(cell["source"])
        exec(compile(src, f"cell-{code_cells}", "exec"), ns)
print(f"executed {code_cells} code cells without error")
print(log.getvalue()[:200])

raw = ns["raw"]
df_clean = ns["df_clean"]
df_model = ns["df_model"]
check = ns["check"]

# 1. No missing values remain after cleaning.
missing_after = df_clean.isnull().sum()
assert missing_after.sum() == 0, missing_after
assert raw.isnull().sum().sum() > 0, "raw frame unexpectedly clean"

# 2. Feature columns are correct.
assert (df_clean["family_size"] == df_clean["SibSp"] + df_clean["Parch"] + 1).all()
assert (df_clean["is_alone"] == (df_clean["family_size"] == 1).astype(int)).all()
assert df_clean["family_size"].between(1, 11).all()
assert set(df_clean["age_group"].cat.categories) == {"child", "teen", "adult", "senior"}

# 3. Categorical columns are numeric after encoding.
expected_cols = [
    "passengerid", "survived", "pclass", "age", "sibsp", "parch", "fare",
    "has_cabin", "family_size", "is_alone", "age_group_code", "sex_male",
    "embarked_q", "embarked_s", "age_group_teen", "age_group_adult",
    "age_group_senior",
]
assert "Sex" not in df_model.columns and "Embarked" not in df_model.columns
assert list(df_model.columns) == expected_cols, list(df_model.columns)
assert all(pd.api.types.is_numeric_dtype(df_model[c]) for c in df_model.columns)
assert df_model["sex_male"].isin([0, 1]).all()

# 4. Saved CSV round-trips with the expected shape and columns.
assert check.shape == df_model.shape == (891, 17), check.shape
assert list(check.columns) == list(df_model.columns)
assert check.isnull().sum().sum() == 0
assert all(pd.api.types.is_numeric_dtype(check[c]) for c in check.columns)

# Extra: cleaned survival stats reproduce Week 1 numbers.
sex_rate = df_clean.groupby("Sex")["Survived"].mean()
assert abs(sex_rate["female"] - raw.groupby("Sex")["Survived"].mean()["female"]) < 1e-9
assert abs(sex_rate["male"] - 0.188908) < 1e-3
class_rate = df_clean.groupby("Pclass")["Survived"].mean()
assert abs(class_rate[1] - 0.629630) < 1e-3

print("PASS: all Week 2 'Done When' criteria verified")
print("titanic_clean.csv shape:", check.shape)
print("columns:", ", ".join(check.columns))
