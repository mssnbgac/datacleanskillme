"""Execute each notebook in place so outputs and charts are saved in the files."""
import nbformat
from nbclient import NotebookClient

for path in ("titanic_week2.ipynb", "titanic_week3.ipynb"):
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3",
                             resources={"metadata": {"path": "."}})
    client.execute()
    nbformat.write(nb, path)

    n_out = n_img = n_err = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            n_out += 1
            if out.get("output_type") == "error":
                n_err += 1
            if "image/png" in out.get("data", {}):
                n_img += 1
    print(f"{path}: outputs={n_out} images={n_img} errors={n_err}")
