"""
Run INC-UMWM on a REAL weighted bipartite edge list (e.g. MovieLens u.data, KONECT/SNAP user-item ratings).

    python3 run_real_graph.py u.data --delim tab --cols 0 1 2 3 --max-edges 20000
    python3 run_real_graph.py ratings.csv --delim , --cols 0 1 2 3 --skip-header

columns: user  item  rating  [timestamp].  If a timestamp column is given, edges are inserted in real arrival order.

Uncertainty model (stated assumption -- change it to match your application):
  true weight  W = rating mapped to 1..100 (this is the hidden value revealed by a query)
  cheap estimate = global mean + user bias + item bias (a baseline predictor fitted on the data)
  interval = estimate +- k * residual_std   (k = --k, default 1.0); if the true weight falls outside, the interval is
  widened just enough to contain it (the model requires w in the area). The fraction that needed widening is reported.
"""
import argparse, csv, math, random, collections, statistics as st
from families import run_edges, show, save

ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("--delim", default="tab"); ap.add_argument("--cols", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--skip-header", action="store_true"); ap.add_argument("--max-edges", type=int, default=20000)
ap.add_argument("--k", type=float, default=1.0); ap.add_argument("--sample", choices=["first", "random"], default="first")
ap.add_argument("--check-every", type=int, default=2000); ap.add_argument("--name", default=None); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
delim = "\t" if a.delim == "tab" else a.delim
rows = []
with open(a.path, newline="") as f:
    rd = csv.reader(f, delimiter=delim)
    if a.skip_header: next(rd)
    for r in rd:
        if len(r) <= max(a.cols[:3]): continue
        try:
            t = float(r[a.cols[3]]) if len(a.cols) > 3 and len(r) > a.cols[3] else 0.0
            rows.append((r[a.cols[0]], r[a.cols[1]], float(r[a.cols[2]]), t))
        except ValueError:
            continue
rows.sort(key=lambda x: x[3])
if len(rows) > a.max_edges:
    rows = rows[: a.max_edges] if a.sample == "first" else sorted(random.Random(a.seed).sample(rows, a.max_edges), key=lambda x: x[3])
seen = set(); rr = []
for r in rows:                                     # keep simple graph (first interaction per pair)
    if (r[0], r[1]) not in seen: seen.add((r[0], r[1])); rr.append(r)
rows = rr
users = {u: i for i, u in enumerate(sorted({r[0] for r in rows}))}; items = {v: i for i, v in enumerate(sorted({r[1] for r in rows}))}
rmin, rmax = min(r[2] for r in rows), max(r[2] for r in rows)
W = [1 + int(round(99 * (r[2] - rmin) / ((rmax - rmin) or 1))) for r in rows]
mu = st.mean(W); bu = collections.defaultdict(list); bi = collections.defaultdict(list)
for r, w in zip(rows, W): bu[r[0]].append(w - mu); bi[r[1]].append(w - mu)
shr = lambda xs, lam=5: sum(xs) / (len(xs) + lam)
est = [mu + shr(bu[r[0]]) + shr(bi[r[1]]) for r in rows]
sd = st.pstdev([w - e for w, e in zip(W, est)])
edges, widened = [], 0
for r, w, e in zip(rows, W, est):
    L = max(0, int(math.floor(e - a.k * sd))); U = int(math.ceil(e + a.k * sd))
    if not (L < w < U): widened += 1
    L = min(L, w - 1); U = max(U, w + 1)
    edges.append((users[r[0]], items[r[1]], L, U, w))
print("loaded %d edges, %d users, %d items; residual std %.1f; intervals widened to contain truth: %.1f%%" % (len(edges), len(users), len(items), sd, 100 * widened / len(edges)))
res = run_edges(a.name or a.path, len(users), len(items), edges, check_every=a.check_every, note="real data, model-based intervals k=%.1f" % a.k)
show(res); save(res, "real_results.jsonl")
