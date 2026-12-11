"""Compare counter output with simulator ground truth."""
import csv, json, sys
import numpy as np

gt = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "belt_demo_gt.json"))
pre = sys.argv[2] if len(sys.argv) > 2 else "results"
belt = list(csv.DictReader(open(pre + "_belt.csv")))
objs = list(csv.DictReader(open(pre + "_objects.csv")))

est_belt = np.array([float(r["belt_cm_s"]) for r in belt])
true_belt = np.array(gt["belt_cm_s"][:len(est_belt)])
err = np.abs(est_belt - true_belt)
run = true_belt > 5
print(f"BELT SPEED  mean abs err (running): {err[run].mean():.2f} cm/s  "
      f"({100 * err[run].mean() / true_belt[run].mean():.1f} %)   p95: {np.percentile(err[run], 95):.2f}")
stop = true_belt < 0.5
print(f"            when truly stopped: max |est| = {np.abs(est_belt[stop]).max():.2f} cm/s "
      f"(stop detected {100 * (np.abs(est_belt[stop]) < 1.0).mean():.0f} % of those frames)")

true_t = np.array([e["t"] for e in gt["events"]])
est_t = np.array([float(o["t_s"]) for o in objs])
print(f"COUNT       truth {len(true_t)}   estimated {len(est_t)}   flux-check {float(belt[-1]['flux_count']):.0f}")

# match each estimated count to nearest unmatched true crossing (<0.8 s)
used, matched = set(), []
for i, te in enumerate(est_t):
    j = int(np.argmin(np.abs(true_t - te)))
    if abs(true_t[j] - te) < 0.8 and j not in used:
        used.add(j); matched.append((i, j))
missed = [k for k in range(len(true_t)) if k not in used]
false = [i for i in range(len(est_t)) if i not in {m[0] for m in matched}]
print(f"            matched {len(matched)}  missed {len(missed)} (t={[round(true_t[k],1) for k in missed]})  "
      f"false {len(false)} (t={[round(est_t[i],1) for i in false]})")

sp_err = []
for i, j in matched:
    v = float(objs[i]["speed_cm_s"])
    if v == v:
        sp_err.append(abs(v - gt["events"][j]["speed_cm_s"]))
sp_err = np.array(sp_err)
print(f"OBJECT SPEED  mean abs err {sp_err.mean():.2f} cm/s, p95 {np.percentile(sp_err, 95):.2f}, n={len(sp_err)}")
