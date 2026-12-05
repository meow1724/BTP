import random, sys
from families import *
rng = random.Random(2024)
cases = [
 ("small sparse ER",      lambda: er(30,30,60,rng),           1),
 ("small dense complete", lambda: complete(25,25,rng),        1),
 ("small dense ER p=.5",  lambda: er(30,30,450,rng),          1),
 ("star K1,1000",         lambda: star(1000,rng),             50),
 ("multi-star 5 hubs",    lambda: multistar(5,600,0.5,rng),   50),
 ("grid 35x35 (road-like)", lambda: grid(35,35,rng),          100),
 ("unbalanced 50x1000 sparse", lambda: er(50,1000,3000,rng),  100),
]
for name, gen, ce in cases:
    nA,nB,pairs = gen(); edges = synth_weights(pairs, rng)
    r = run_edges(name, nA, nB, edges, check_every=ce); show(r); save(r)

# ---- next batch ----
rng = random.Random(77)
cases = [
 ("large sparse ER 1000",   lambda: er(1000,1000,3000,rng),        500),
 ("hub power-law a=1.0",    lambda: chung_lu(400,400,3000,1.0,rng), 500),
 ("hub power-law a=0.6",    lambda: chung_lu(400,400,3000,0.6,rng), 500),
 ("community SBM 6 blocks", lambda: sbm(200,200,6,0.08,0.004,rng),  500),
 ("large dense ER 80 p=.5", lambda: er(80,80,3200,rng),             400),
]
for name, gen, ce in cases:
    nA,nB,pairs = gen(); edges = synth_weights(pairs, rng)
    r = run_edges(name, nA, nB, edges, check_every=ce); show(r); save(r)

# ---- next batch ----
rng = random.Random(5)
cases = [
 ("XL sparse ER 3000",      lambda: er(3000,3000,9000,rng),   1500),
 ("XL dense ER 150 p=.35",  lambda: er(150,150,7875,rng),     1000),
]
for name, gen, ce in cases:
    nA,nB,pairs = gen(); edges = synth_weights(pairs, rng)
    r = run_edges(name, nA, nB, edges, check_every=ce, n_ckpt=4); show(r); save(r)
