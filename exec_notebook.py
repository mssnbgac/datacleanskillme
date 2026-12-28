"""Execute titanic_week2.ipynb in place so outputs and charts are saved in the file."""
import nbformat
from nbclient import NotebookClient

nb = nbformat.read("titanic_week2.ipynb", as_version=4)
client = NotebookClient(nb, timeout=300, kernel_name="python3",
                         resources={"metadata": {"path": "."}})
client.execute()
nbformat.write(nb, "titanic_week2.ipynb")

# Report what got embedded.
n_out = n_img = n_err = 0
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    for out in cell.get("outputs", []):
        n_out += 1
        if out.get("output_type") == "error":
            n_err += 1
        data = out.get("data", {})
        if "image/png" in data:
            n_img += 1
print(f"code cells: {sum(c.cell_type == 'code' for c in nb.cells)}")
print(f"outputs embedded: {n_out}, images embedded: {n_img}, errors: {n_err}")
