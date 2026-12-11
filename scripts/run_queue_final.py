"""Alpha-sweep queue (review #7), run after run_queue.py. Usage: run_queue.py NOTEBOOK PROJECT_PARENT WORKER_ID N_WORKERS
Loads the revised notebook's definitions and runs this worker's share of the job list, in order.
Finished runs are skipped (the notebook reloads them), so the script can be restarted at any time."""
import json, os, sys, time, traceback
import matplotlib
matplotlib.use("Agg")

nb_path, parent, wid, nw = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.chdir(parent)
nb = json.load(open(nb_path, encoding="utf8"))
G = {"__name__": "__main__"}
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"]); f = s.splitlines()[0]
    if any(t in f for t in ("==== 1.", "==== 2.", "==== 3.", "==== 4. Data", "==== 5.", "==== 6.", "==== 9.", "==== 10.", "==== 14.")):
        exec(compile(s, f, "exec"), G)
CFG, REC, MU = G["CFG"], G["STUDY_RECIPE"], G["FEDPROX_MU"]
BASE = dict(CFG)
ALPHAS = (0.1, 1.0, 10.0)

if wid < 0:   # prepare: create the client splits for new seeds once, before parallel workers start (avoids a write race)
    for seed in (42, 43, 44):
        for a in ALPHAS:
            CFG.update(split="noniid", seed=seed, dirichlet_alpha=a); G["make_client_split"]()
    CFG.clear(); CFG.update(BASE)
    print("splits ready:", sorted(f for f in os.listdir(G["CKPT_DIR"]) if f.startswith("split_"))); sys.exit(0)

# estimated minutes per run on this laptop (measured), used only to balance the workers
EST = {("fl", "fedavg", 0.0): 9, ("fl", "fedavg", 0.4): 6, ("fl", "fedavg", 0.8): 3.5,
       ("fl", "fedprox", 0.0): 10, ("fl", "fedprox", 0.4): 7, ("fl", "fedprox", 0.8): 5.5,
       ("matched",): 11, ("published",): 9}

def fl(split, algo, level, seed, partial="auto", mu=None):
    mu = (MU if algo == "fedprox" else 0.01) if mu is None else mu
    est = EST[("fl", "fedavg" if partial == "discard" or (partial == "auto" and algo == "fedavg") else "fedprox", level)]
    return dict(kind="fl", split=split, algo=algo, level=level, seed=seed, partial=partial, mu=mu, est=est)

jobs = []
# final-night order: mu sweep at 3/4 (review #9), alpha sweep 0/4 then 3/4 (review #7), mu sweep at 0/4 last
for seed in (42, 43, 44, 45, 46):
    for mu in (0.001, 0.01, 1.0):
        jobs.append(fl("noniid", "fedprox", 0.8, seed, mu=mu))
for level in (0.0, 0.8):
    for seed in (42, 43, 44):
        for a in ALPHAS:
            for algo in ("fedavg", "fedprox"):
                j = fl("noniid", algo, level, seed); j["alpha"] = a; jobs.append(j)
for seed in (42, 43, 44, 45, 46):
    for mu in (0.001, 0.01, 1.0):
        jobs.append(fl("noniid", "fedprox", 0.0, seed, mu=mu))

# greedy split by estimated time, keeping the order
load = [0.0] * nw; mine = []
for j in jobs:
    w = min(range(nw), key=lambda i: load[i]); load[w] += j["est"]
    if w == wid:
        mine.append(j)
print(f"worker {wid}: {len(mine)} jobs, ~{load[wid] / 60:.1f} h estimated (all workers: {len(jobs)} jobs)", flush=True)

def describe(j):
    if j["kind"] == "fl":
        return f"FL {j['split']} alpha={j.get('alpha', 0.5)} {j['algo']} mu={j['mu']} partial={j['partial']} level={j['level']} seed={j['seed']}"
    return f"{j['kind']} central {j.get('split', 'full')} seed={j['seed']}"

for k, j in enumerate(mine, 1):
    CFG.clear(); CFG.update(BASE)
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] START {k}/{len(mine)} {describe(j)}", flush=True)
    try:
        if j["kind"] == "fl":
            CFG.update(REC[j["split"]])
            CFG.update(split=j["split"], algo=j["algo"], mu=j["mu"], partial=j["partial"], stragglers=j["level"], seed=j["seed"])
            if "alpha" in j:
                CFG.update(dirichlet_alpha=j["alpha"])
            r = G["run_federated"]()
        elif j["kind"] == "matched":
            CFG.update(REC[j["split"]]); CFG.update(split=j["split"], seed=j["seed"])
            _, r = G["run_central"](28, matched=True)
        else:
            CFG.update(augment=False, pretrained=False, label_smoothing=0.0, weight_decay=0.0, seed=j["seed"])
            _, r = G["run_central"](28)
        print(f"[{time.strftime('%H:%M:%S')}] DONE  {k}/{len(mine)} {r['run']} | {(time.time() - t0) / 60:.1f} min | "
              f"acc {r['acc']:.3f} auc {r['auc']:.3f}", flush=True)
    except Exception:
        print(f"[{time.strftime('%H:%M:%S')}] FAILED {k}/{len(mine)} {describe(j)}\n{traceback.format_exc()}", flush=True)
print(f"[{time.strftime('%H:%M:%S')}] WORKER {wid} FINISHED", flush=True)
