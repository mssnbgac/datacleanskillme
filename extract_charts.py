"""Extract the embedded chart PNGs from the executed notebook into ./charts."""
import base64
import nbformat

nb = nbformat.read("titanic_week2.ipynb", as_version=4)

names = ["fare_boxplots_before_after.png", "age_group_survival.png"]
idx = 0
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    for out in cell.get("outputs", []):
        data = out.get("data", {})
        if "image/png" not in data:
            continue
        path = f"charts/{names[idx]}"
        with open(path, "wb") as f:
            f.write(base64.b64decode(data["image/png"]))
        print("wrote", path)
        idx += 1

print("images extracted:", idx)
