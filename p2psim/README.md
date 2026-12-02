# BTHED issuing committee: P2P simulation

Discrete-event simulation (Python 3, SimPy 4, NumPy, Matplotlib) used in
Section "Simulation of the Issuing Committee" of the paper.
It models message transfers in a wide-area network model, the evaluation and
upload queues of the issuing peers, churn and restarts; cryptographic costs are
parameters (see the docstring of `sim.py` and the class `Cfg`).

    pip install simpy numpy matplotlib
    python3 experiments.py   # all tables and figure data -> results.json (about 15 min on 2 cores)
    python3 fig.py           # fig-p2psim.pdf

Seeds are fixed, so the runs are reproducible.

## Where each result appears in the paper (Section VIII-B)

| results.json key | Paper                                     |
|------------------|-------------------------------------------|
| e1               | Table 5 (network overhead per session)    |
| e2               | Fig. 6(a) (churn)                         |
| e3               | Fig. 6(b) (load)                          |
| e4               | Table 6 (sensitivity to unmeasured costs) |
| capacity_base    | capacity bounds quoted in the text        |
