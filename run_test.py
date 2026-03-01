import sys
sys.path.insert(0, r'c:\Users\nihre\OneDrive\Desktop\StringSync')
print("Python version:", sys.version)
print("Testing imports...")
from training.step1_split import run
print("Import OK, running split...")
t, v, ts = run()
print(f"SPLIT OK: {len(t)} train, {len(v)} val, {len(ts)} test stems")
