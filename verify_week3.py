"""Execute every code cell of titanic_week3.ipynb in order, then assert the
Week 3 'Done When' criteria. Writes its own report to verify_week3_output.txt."""
import io
import json
import os
from contextlib import redirect_stdout

import matplotlib

matplotlib.use("Agg")

import nbformat  # noqa: E402

NB = "titanic_week3.ipynb"
lines = []

nb = nbformat.read(NB, as_version=4)
ns = {"__name__": "__main__"}
cell_log = io.StringIO()
code_cells = 0
with redirect_stdout(cell_log):
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        code_cells += 1
        exec(compile("".join(cell["source"]), f"cell-{code_cells}", "exec"), ns)
lines.append(f"executed {code_cells} code cells without error")

X_train = ns["X_train"]
X_test = ns["X_test"]
FEATURES = ns["FEATURES"]
metrics = ns["metrics"]
pred_forest = ns["pred_forest"]
pred_logreg = ns["pred_logreg"]
forest = ns["forest"]
logreg = ns["logreg"]
joblib = ns["joblib"]

# 1. Train/test split does not mix rows.
assert set(X_train.index).isdisjoint(X_test.index)
assert len(X_train) == 712 and len(X_test) == 179
assert list(X_train.columns) == list(X_test.columns) == FEATURES

# 2. Both models trained and produced test predictions.
assert len(pred_logreg) == len(pred_forest) == 179

# 3. Accuracy/precision/recall and confusion matrices exist for both models.
for name, m in [("logistic_regression", metrics["logistic_regression"]),
                ("random_forest", metrics["random_forest"])]:
    for k in ("accuracy", "precision", "recall"):
        assert 0.0 <= m[k] <= 1.0, (name, k, m[k])
assert metrics["logistic_regression"]["accuracy"] >= 0.75
assert metrics["random_forest"]["accuracy"] >= 0.75

# 4. Saved model reloads and still predicts identically.
artifact = joblib.load("models/best_model.joblib")
assert artifact["features"] == FEATURES
reloaded_pred = artifact["model"].predict(X_test[artifact["features"]])
if "random_forest_tuned" in metrics and artifact["model_name"] == "random_forest_tuned":
    assert (reloaded_pred == ns["pred_best"]).all()
elif artifact["model_name"] == "random_forest":
    assert (reloaded_pred == pred_forest).all()
else:
    assert (reloaded_pred == pred_logreg).all()
assert os.path.getsize("models/best_model.joblib") > 0

# Metrics JSON also written for the README / LinkedIn numbers.
with open("metrics_week3.json", "r", encoding="utf-8") as f:
    persisted = json.load(f)
assert persisted["best_model"] == artifact["model_name"]

lines.append("PASS: all Week 3 'Done When' criteria verified")
lines.append("metrics: " + json.dumps(
    {k: {m: round(v, 4) for m, v in d.items()} for k, d in metrics.items()}))
lines.append("best model artifact: " + artifact["model_name"])
lines.append("cell output tail:")
lines.append(cell_log.getvalue()[-4000:])

with open("verify_week3_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
