"""Graph families + real-data builders + a general runner for INC-UMWM."""
import json, math, random, time, statistics as st
import numpy as np
from inc_umwm import IncUMWM, check_state, rebuild_scipy, nu_u


# ---------------------------------------------------------------- structural families -> list of (a, b) pairs
def er(nA, nB, m, rng):
    s = set()
    while len(s) < m:
        s.add((rng.randrange(nA), rng.randrange(nB)))
    return nA, nB, list(s)


def complete(nA, nB, rng):
    return nA, nB, [(a, b) for a in range(nA) for b in range(nB)]


def star(nB, rng):
    return 1, nB, [(0, b) for b in range(nB)]


def multistar(h, leaves, frac, rng):
    return h, leaves, [(a, b) for a in range(h) for b in range(leaves) if rng.random() < frac]


def chung_lu(nA, nB, m, alpha, rng):
    """bipartite power-law graph (hubs on both sides), Zipf degree weights ~ rank^-alpha."""
    wa = [(i + 1) ** -alpha for i in range(nA)]
    wb = [(i + 1) ** -alpha for i in range(nB)]
    s = set()
    while len(s) < m:
        a = rng.choices(range(nA), wa)[0]
        b = rng.choices(range(nB), wb)[0]
        s.add((a, b))
    return nA, nB, list(s)


def grid(r, c, rng):
    """r x c grid graph (road-network-like), bipartite by checkerboard colouring."""
    idA, idB = {}, {}
    for i in range(r):
        for j in range(c):
            (idA if (i + j) % 2 == 0 else idB)[(i, j)] = len(idA if (i + j) % 2 == 0 else idB)
    pairs = []
    for i in range(r):
        for j in range(c):
            for di, dj in ((1, 0), (0, 1)):
                p, q = (i, j), (i + di, j + dj)
                if q[0] < r and q[1] < c:
                    a, b = (p, q) if p in idA else (q, p)
                    pairs.append((idA[a], idB[b]))
    return len(idA), len(idB), pairs


def sbm(nA, nB, k, p_in, p_out, rng):
    pairs = []
    for a in range(nA):
        for b in range(nB):
            if rng.random() < (p_in if a % k == b % k else p_out):
                pairs.append((a, b))
    return nA, nB, pairs


def synth_weights(pairs, rng, p_unc=0.5, width=15, wmax=100):
    out = []
    for (a, b) in pairs:
        w = rng.randint(1, wmax)
        if rng.random() < p_unc:
            x = rng.randint(1, min(width, w)); y = rng.randint(1, width)
            out.append((a, b, w - x, w + y, w))
        else:
            out.append((a, b, None, None, w))
    return out


# ---------------------------------------------------------------- general runner
def run_edges(name, nA, nB, edges, check_every=0, n_ckpt=6, note=""):
    alg = IncUMWM(nA, nB)
    m = len(edges)
    ckpts = set(max(0, int(m * (i + 1) / n_ckpt) - 1) for i in range(n_ckpt))
    per, sc, errs, nchecks = [], [], 0, 0
    for i, (a, b, lo, hi, w) in enumerate(edges):
        t0 = time.perf_counter()
        alg.insert(a, b, lo, hi, w)
        per.append((time.perf_counter() - t0, alg.last_insert_queries, alg.last_insert_dijkstra))
        if check_every and ((i + 1) % check_every == 0 or i == m - 1):
            nchecks += 1
            errs += bool(check_state(alg))
        if i in ckpts:
            t0 = time.perf_counter(); rebuild_scipy(alg); sc.append(time.perf_counter() - t0)
    noq = [p for p in per if p[1] == 0]
    degA = [0] * nA; degB = [0] * nB
    for (a, b, *_ ) in edges:
        degA[a] += 1; degB[b] += 1
    n_unc = sum(1 for e in edges if e[2] is not None)
    nu = nu_u(nA, nB, edges)
    t_noq = st.mean(p[0] for p in noq) if noq else float("nan")
    r = dict(name=name, nA=nA, nB=nB, m=m, maxdegA=max(degA), maxdegB=max(degB), n_unc=n_unc, nu_u=nu,
             queries=alg.queries, rounds=alg.rounds,
             frac_noquery=len(noq) / m, ms_inc_noq=1e3 * t_noq, ms_inc_all=1e3 * st.mean(p[0] for p in per),
             ms_inc_max=1e3 * max(p[0] for p in per), dj_noq=sorted(set(p[2] for p in noq)),
             ms_rebuild_scipy=1e3 * st.mean(sc), speedup_vs_scipy=st.mean(sc) / t_noq if noq else float("nan"),
             checks=nchecks, check_failures=errs, note=note)
    return r


def show(r):
    q_over_unc = 100 * r["queries"] / max(r["n_unc"], 1)
    print("%-26s nA=%-5d nB=%-5d m=%-5d maxdeg=%-4d | unc=%-5d q=%-5d (%3.0f%%) R=%-4d q/R=%5.2f nu=%-4d | noQ=%4.1f%% inc=%7.3fms rebuild=%8.3fms x%5.2f | dj=%s checks=%d fail=%d" % (
        r["name"], r["nA"], r["nB"], r["m"], max(r["maxdegA"], r["maxdegB"]), r["n_unc"], r["queries"], q_over_unc,
        r["rounds"], r["queries"] / max(r["rounds"], 1), r["nu_u"], 100 * r["frac_noquery"], r["ms_inc_noq"],
        r["ms_rebuild_scipy"], r["speedup_vs_scipy"], r["dj_noq"], r["checks"], r["check_failures"]), flush=True)


def save(r, path="family_results.jsonl"):
    with open(path, "a") as f:
        f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------- real-data builders
def sketch_matching_edges(X, r, k, rng, scale=1000, split_seed=0):
    """Entity-matching style graph from REAL feature data X (rows = records).
    Split records into two sides A,B. Cheap sketch = r-dim PCA projection; exact similarity = full-dimensional distance.
    For every edge the interval is a PROVABLE bound on the exact distance:
        d_full^2 = d_low^2 + |res_i - res_j|^2,  |rho_i - rho_j| <= |res_i - res_j| <= rho_i + rho_j.
    Weight = scale*exp(-d^2/(2 sigma^2)) (monotone decreasing in distance). Candidate edges: k nearest B records
    (by cheap distance) for each A record.  Querying an edge = computing the exact full-dimensional similarity."""
    X = np.asarray(X, float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    n = X.shape[0]
    idx = list(range(n)); random.Random(split_seed).shuffle(idx)
    A_idx, B_idx = idx[: n // 2], idx[n // 2: 2 * (n // 2)]
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Vt[:r].T
    low = Xc @ P
    rho = np.sqrt(np.maximum((Xc ** 2).sum(1) - (low ** 2).sum(1), 0))
    LA, LB = low[A_idx], low[B_idx]
    d2low = ((LA[:, None, :] - LB[None, :, :]) ** 2).sum(-1)
    pairs, dlo, dhi, dfull = [], [], [], []
    for ia in range(len(A_idx)):
        nn = np.argpartition(d2low[ia], k)[:k]
        for ib in nn:
            i, j = A_idx[ia], B_idx[ib]
            dl2 = d2low[ia, ib]
            dlo.append(math.sqrt(dl2 + (rho[i] - rho[j]) ** 2))
            dhi.append(math.sqrt(dl2 + (rho[i] + rho[j]) ** 2))
            dfull.append(float(np.linalg.norm(Xc[i] - Xc[j])))
            pairs.append((ia, int(ib)))
    sigma = float(np.median(dfull))
    f = lambda d: scale * math.exp(-d * d / (2 * sigma * sigma))
    edges, contained = [], 0
    for (a, b), l, h, d in zip(pairs, dlo, dhi, dfull):
        assert l - 1e-9 <= d <= h + 1e-9, "bound violated"
        w = max(1, int(round(f(d))))
        L = max(0, int(math.floor(f(h))) - 1)
        U = int(math.ceil(f(l))) + 1
        L = min(L, w - 1); U = max(U, w + 1)
        edges.append((a, b, L, U, w))
    order = list(range(len(edges))); rng.shuffle(order)
    return len(A_idx), len(B_idx), [edges[i] for i in order]


def double_cover_edges(G, rng, rel=0.4, scale=1):
    """real non-bipartite graph -> bipartite double cover. Weights = real edge weights (integers);
    uncertainty interval = +-rel*w (synthetic assumption)."""
    nodes = list(G.nodes()); ix = {v: i for i, v in enumerate(nodes)}
    edges = []
    for u, v, d in G.edges(data=True):
        w = int(d.get("weight", 1)) * scale
        w = max(w, 1)
        h = max(1, int(math.ceil(rel * w)))
        for (a, b) in ((ix[u], ix[v]), (ix[v], ix[u])):
            edges.append((a, b, max(0, w - h), w + h, w))
    rng.shuffle(edges)
    return len(nodes), len(nodes), edges
