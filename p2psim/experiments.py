"""Runs all experiments of the paper (Section VIII-B) and writes results.json.
Usage: python3 experiments.py   (about 10 minutes on 4 cores; seeds are fixed)."""
import json, math
import numpy as np
from multiprocessing import Pool
from sim import Cfg, Sim, capacity

MB = 1e6
S1, S2 = 88 * MB, 13 * MB          # estimated user messages (Section VIII-B)

def run_seq(args):
    kw, seed, k = args
    c = Cfg(**kw); s = Sim(c, seed); s.sequential_clients(k)
    return dict(kw=kw, dur=[d for ok, d in s.sessions], ok=[ok for ok, d in s.sessions],
                tok=[l for l, n in s.tokens], nsess=[n for l, n in s.tokens])

def run_load(args):
    kw, seed, lam, k = args
    c = Cfg(**kw); s = Sim(c, seed); s.poisson_clients(lam, k)
    L = [l for l, n in s.tokens]
    return dict(kw=kw, lam=lam, lat=L[len(L) // 10:])

def scaled(total):
    return dict(S1=total * MB * 88 / 101, S2=total * MB * 13 / 101)

if __name__ == '__main__':
    out = {}
    with Pool() as pool:
        # E1: network overhead per session, no churn, no load
        jobs = []
        for total in [0, 12, 50, 101, 200]:
            for bc in [20, 100]:
                for mode in ['direct', 'relay', 'split']:
                    jobs.append((dict(t=5, mode=mode, Bc=bc * 1e6 / 8, **scaled(total)), 7, 100))
        for t in [3, 7]:
            for mode in ['direct', 'relay', 'split']:
                jobs.append((dict(t=t, mode=mode, S1=S1, S2=S2), 7, 100))
        e1 = []
        for r in pool.map(run_seq, jobs):
            c = Cfg(**r['kw']); comp = c.T1 + c.T2 + c.Tc + c.Tfin
            ov = np.array(r['dur']) - comp
            e1.append(dict(t=c.t, mode=c.mode, bc=c.Bc * 8 / 1e6, total=round((c.S1 + c.S2) / MB),
                           med=float(np.median(ov)), p95=float(np.percentile(ov, 95))))
        out['e1'] = e1
        # E2: churn
        jobs = []
        series = [('exp', 'random', 5), ('weibull', 'random', 5), ('weibull', 'oldest', 5),
                  ('exp', 'random', 3), ('exp', 'random', 7)]
        mons = [5, 10, 30, 60, 360, 1440]
        for dist, pol, t in series:
            for mon in mons:
                for seed in range(4):
                    jobs.append((dict(t=t, M_on=mon * 60.0, on_dist=dist, policy=pol, S1=S1, S2=S2), 100 + seed, 250))
        res = pool.map(run_seq, jobs)
        base = {t: pool.apply(run_seq, ((dict(t=t, S1=S1, S2=S2), 5, 200),)) for t in [3, 5, 7]}
        e2 = []
        for dist, pol, t in series:
            D = float(np.mean(base[t]['dur']))
            for mon in mons:
                rs = [r for r in res if r['kw']['t'] == t and r['kw']['on_dist'] == dist
                      and r['kw']['policy'] == pol and r['kw']['M_on'] == mon * 60.0]
                ok = sum((r['ok'] for r in rs), []); ns = sum((r['nsess'] for r in rs), [])
                tok = sum((r['tok'] for r in rs), [])
                e2.append(dict(dist=dist, policy=pol, t=t, M_on_min=mon, D=D, p_sim=float(np.mean(ok)),
                               n_sess=len(ok), p_ana=math.exp(-t * D / (mon * 60.0)),
                               sess_per_token=float(np.mean(ns)), tok_med=float(np.median(tok))))
        out['e2'] = e2
        # E4: sensitivity (t=5, split, mean online time 30 min, exponential)
        variants = [('base', {}), ('T', dict(T1=3.5, T2=3.5)), ('T', dict(T1=7.5, T2=7.5)),
                    ('Tc', dict(Tc=60.0)), ('Tc', dict(Tc=300.0)),
                    ('S', scaled(12)), ('S', scaled(50))]
        jobs = []
        for name, kw in variants:
            full = dict(dict(S1=S1, S2=S2), **kw)
            for seed in range(4):
                jobs.append((dict(full, M_on=1800.0), 300 + seed, 250))
        res = pool.map(run_seq, jobs)
        e4 = []
        for i, (name, kw) in enumerate(variants):
            rs = res[4 * i: 4 * i + 4]
            c = Cfg(**rs[0]['kw']); cpu, bw = capacity(c)
            ok = sum((r['ok'] for r in rs), []); dur = sum((r['dur'] for r in rs), [])
            ns = sum((r['nsess'] for r in rs), []); tok = sum((r['tok'] for r in rs), [])
            e4.append(dict(name=name, T=c.T1 + c.T2, Tc=c.Tc, total=round((c.S1 + c.S2) / MB),
                           D=float(np.mean([d for d, o in zip(dur, ok) if o])), p_sim=float(np.mean(ok)),
                           sess_per_token=float(np.mean(ns)), tok_med=float(np.median(tok)),
                           cap_cpu_h=cpu * 3600, cap_bw_h=bw * 3600))
        out['e4'] = e4
        # E3: load (n=20, t=5, split, mean online time 6 h)
        c0 = Cfg(S1=S1, S2=S2); lam_max = min(capacity(c0))
        jobs = []
        for rho in [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]:
            for pol in ['random', 'least']:
                for seed in range(4):
                    jobs.append((dict(S1=S1, S2=S2, M_on=360 * 60.0, policy=pol), 1000 + seed, rho * lam_max, 3000))
        res = pool.map(run_load, jobs)
        e3 = []
        for rho in [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]:
            for pol in ['random', 'least']:
                rs = [r for r in res if abs(r['lam'] - rho * lam_max) < 1e-12 and r['kw']['policy'] == pol]
                L = sum((r['lat'] for r in rs), [])
                e3.append(dict(rho=rho, policy=pol, lam=rho * lam_max, lam_max=lam_max,
                               med=float(np.median(L)), p95=float(np.percentile(L, 95)), n=len(L)))
        out['e3'] = e3
        out['capacity_base'] = dict(zip(['cpu', 'bw'], capacity(c0)))
    json.dump(out, open('results.json', 'w'), indent=1)
