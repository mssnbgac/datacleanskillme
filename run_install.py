import subprocess
import sys

proc = subprocess.run(
    [sys.executable, "-m", "pip", "install", "scikit-learn"],
    capture_output=True, text=True,
)
tail = (proc.stdout + proc.stderr).strip().splitlines()[-25:]
with open("install_result.txt", "w", encoding="utf-8") as f:
    f.write(f"returncode: {proc.returncode}\n")
    f.write("\n".join(tail) + "\n")
