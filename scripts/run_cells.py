"""Run selected code cells of a notebook in one Python process (local GPU). Usage: run_cells.py NOTEBOOK PROJECT_PARENT CELL [CELL ...]
PROJECT_PARENT is the folder that contains FedREF-Med/ (the notebook uses ./FedREF-Med when not on Colab)."""
import json, os, sys, time
import matplotlib
matplotlib.use("Agg")

nb_path, parent, wanted = sys.argv[1], sys.argv[2], [int(c) for c in sys.argv[3:]]
os.chdir(parent)
nb = json.load(open(nb_path, encoding="utf8"))
G = {"__name__": "__main__"}
for i in wanted:
    cell = nb["cells"][i]
    assert cell["cell_type"] == "code", i
    src = "".join(cell["source"])
    print(f"\n######## cell {i}: {src.splitlines()[0][:100]}", flush=True)
    t0 = time.time()
    exec(compile(src, f"cell{i}", "exec"), G)
    print(f"######## cell {i} done in {time.time() - t0:.0f}s", flush=True)
print("ALL CELLS DONE", flush=True)
