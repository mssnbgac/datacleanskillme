import sys

lines = [f"executable: {sys.executable}", f"version: {sys.version}"]
try:
    import pip
    lines.append(f"pip module: {pip.__version__}")
except Exception as e:
    lines.append(f"pip module failed: {e!r}")
try:
    import sklearn
    lines.append(f"sklearn: {sklearn.__version__}")
except Exception as e:
    lines.append(f"sklearn failed: {e!r}")
try:
    import joblib
    lines.append(f"joblib: {joblib.__version__}")
except Exception as e:
    lines.append(f"joblib failed: {e!r}")

with open("diag_result.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
