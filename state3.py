"""Write a status report for the Week 3 artifacts (self-contained output file)."""
import json
import os

import nbformat

lines = []
for path in ("titanic_week2.ipynb", "titanic_week3.ipynb"):
    if not os.path.exists(path):
        lines.append(f"{path}: MISSING")
        continue
    nb = nbformat.read(path, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    outs = sum(len(c.get("outputs", [])) for c in code)
    imgs = sum(1 for c in code for o in c.get("outputs", [])
               if "image/png" in o.get("data", {}))
    errs = sum(1 for c in code for o in c.get("outputs", [])
               if o.get("output_type") == "error")
    counts = [c.get("execution_count") for c in code]
    err_texts = [o.get("ename") for c in code for o in c.get("outputs", [])
                 if o.get("output_type") == "error"]
    lines.append(f"{path}: code={len(code)} outputs={outs} images={imgs} "
                 f"errors={errs} exec_counts={counts} err_names={err_texts}")

for p in ("data/titanic_clean.csv", "models/best_model.joblib",
          "metrics_week3.json", "charts/confusion_matrix_logreg.png",
          "charts/confusion_matrix_rf.png", "charts/feature_importance_rf.png",
          "charts/fare_boxplots_before_after.png", "charts/age_group_survival.png"):
    lines.append(f"{p}: {'present(' + str(os.path.getsize(p)) + 'B)' if os.path.exists(p) else 'MISSING'}")

if os.path.exists("metrics_week3.json"):
    with open("metrics_week3.json", encoding="utf-8") as f:
        m = json.load(f)
    lines.append("metrics content: " + json.dumps(m))

with open("state3_result.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
