import random, networkx as nx, numpy as np
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from families import *
rng = random.Random(3)

print("--- REAL feature data: entity-matching graphs with provable cheap-sketch intervals ---")
for dname, loader, rs, k in [("digits(1797x64)", load_digits, [4,8,16], 5),
                             ("breast_cancer(569x30)", load_breast_cancer, [3,6], 5),
                             ("wine(178x13)", load_wine, [3], 5)]:
    X = loader().data
    for r in rs:
        nA,nB,edges = sketch_matching_edges(X, r, k, rng)
        rr = run_edges("%s sketch r=%d"%(dname,r), nA, nB, edges, check_every=max(1,len(edges)//12), note="real features; provable intervals")
        show(rr); save(rr, "real_results.jsonl")

print("--- REAL network topology + real weights (bipartite double cover), synthetic +-40%% interval ---")
G = nx.les_miserables_graph()
nA,nB,edges = double_cover_edges(G, rng, rel=0.4)
rr = run_edges("LesMis double cover", nA, nB, edges, check_every=1, note="real co-occurrence weights"); show(rr); save(rr,"real_results.jsonl")
G = nx.karate_club_graph()
nA,nB,edges = double_cover_edges(G, rng, rel=0.4)
rr = run_edges("Karate double cover", nA, nB, edges, check_every=1, note="real interaction weights"); show(rr); save(rr,"real_results.jsonl")

print("--- REAL bipartite network: Davis Southern Women (women x events), synthetic weights ---")
B = nx.davis_southern_women_graph()
women = [n for n,d in B.nodes(data=True) if d["bipartite"]==0]; events = [n for n,d in B.nodes(data=True) if d["bipartite"]==1]
wi = {n:i for i,n in enumerate(women)}; ei = {n:i for i,n in enumerate(events)}
pairs = [(wi[u],ei[v]) if u in wi else (wi[v],ei[u]) for u,v in B.edges()]
rng.shuffle(pairs)
edges = synth_weights(pairs, rng)
rr = run_edges("Southern Women", len(women), len(events), edges, check_every=1, note="real topology, synthetic weights"); show(rr); save(rr,"real_results.jsonl")
