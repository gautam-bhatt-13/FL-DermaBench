"""Second-review queue: SCAFFOLD/FedNova (K=4) and K=8/16 (FedAvg/FedProx). Usage: run_queue.py NOTEBOOK PROJECT_PARENT WORKER_ID N_WORKERS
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
SEEDS = (42, 43, 44, 45, 46)

def min_size(K):          # same relative floor as K=4 (300 images): 300 x 4 / K
    return 300 * 4 // K

if wid < 0:   # prepare: create the K=8 / K=16 client splits once, before parallel workers start (avoids a write race)
    for seed in SEEDS:
        for K in (8, 16):
            CFG.clear(); CFG.update(BASE)
            CFG.update(split="noniid", seed=seed, num_clients=K, min_client_size=min_size(K)); G["make_client_split"]()
    print("splits ready:", sorted(f for f in os.listdir(G["CKPT_DIR"]) if f.startswith("split_noniid_K"))); sys.exit(0)

# estimated minutes per run with 3 workers (measured last night), used only to balance the workers
EST = {("fedavg", 0): 20, ("fedavg", 1): 12, ("fedavg", 2): 6, ("fedprox", 0): 20, ("fedprox", 1): 17, ("fedprox", 2): 14,
       ("scaffold", 0): 26, ("scaffold", 1): 22, ("scaffold", 2): 18, ("fednova", 0): 20, ("fednova", 1): 17, ("fednova", 2): 14}

def fl(split, algo, level, seed, K=4, partial="auto"):
    lv = 0 if level == 0 else (1 if level in (0.4, 0.5) else 2)
    est = EST[("fedavg" if partial == "discard" or (partial == "auto" and algo == "fedavg") else
               ("fedprox" if algo == "fedavg" else algo), lv)]
    return dict(kind="fl", split=split, algo=algo, level=level, seed=seed, K=K, partial=partial,
                mu=MU if algo == "fedprox" else 0.01, est=est)

jobs = []
# review 2 #1: SCAFFOLD + FedNova, K=4, non-IID first (severe interruption first)
for level in (0.8, 0.0, 0.4):
    for seed in SEEDS:
        for algo in ("scaffold", "fednova"):
            jobs.append(fl("noniid", algo, level, seed))
# review 2 #2: K=8 and K=16, FedAvg + FedProx, non-IID; 75% and 0% first, then 50%
for level in (0.75, 0.0, 0.5):
    for seed in SEEDS:
        for K in (8, 16):
            for algo in ("fedavg", "fedprox"):
                jobs.append(fl("noniid", algo, level, seed, K=K))
# SCAFFOLD + FedNova under IID data
for level in (0.8, 0.0, 0.4):
    for seed in SEEDS:
        for algo in ("scaffold", "fednova"):
            jobs.append(fl("iid", algo, level, seed))
# mechanism check at larger K: standard objective with partial updates kept, 75% interrupted
for seed in SEEDS:
    for K in (8, 16):
        jobs.append(fl("noniid", "fedavg", 0.75, seed, K=K, partial="accept"))

# greedy split by estimated time, keeping the order
load = [0.0] * nw; mine = []
for j in jobs:
    w = min(range(nw), key=lambda i: load[i]); load[w] += j["est"]
    if w == wid:
        mine.append(j)
print(f"worker {wid}: {len(mine)} jobs, ~{load[wid] / 60:.1f} h estimated (all workers: {len(jobs)} jobs)", flush=True)

def describe(j):
    if j["kind"] == "fl":
        return f"FL {j['split']} K={j['K']} {j['algo']} mu={j['mu']} partial={j['partial']} level={j['level']} seed={j['seed']}"
    return f"{j['kind']} central {j.get('split', 'full')} seed={j['seed']}"

for k, j in enumerate(mine, 1):
    CFG.clear(); CFG.update(BASE)
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] START {k}/{len(mine)} {describe(j)}", flush=True)
    try:
        if j["kind"] == "fl":
            CFG.update(REC[j["split"]])
            CFG.update(split=j["split"], algo=j["algo"], mu=j["mu"], partial=j["partial"], stragglers=j["level"], seed=j["seed"])
            CFG.update(num_clients=j["K"], min_client_size=min_size(j["K"]))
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
