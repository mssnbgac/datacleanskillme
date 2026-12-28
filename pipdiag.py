import sys
print(sys.executable)
try:
    import pip
    print("pip", pip.__version__)
except Exception as e:
    print("pip import failed:", e)
