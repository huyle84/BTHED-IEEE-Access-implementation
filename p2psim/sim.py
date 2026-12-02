"""Discrete-event simulation of a BTHED issuing committee in a wide-area network model.

Model (defaults in Cfg; the experiments override them in experiments.py):
  * Nodes (issuing peers and clients) are placed uniformly in a unit square; the
    round-trip time between two nodes is RTT_MIN + (RTT_MAX-RTT_MIN)*dist/sqrt(2),
    and every message gets an extra exponential jitter of mean JIT.
  * Every node sends over its own uplink (FIFO, store-and-forward, no loss);
    downlinks never limit.
  * The user's two messages reach the t peers of the active set S in one of
    three ways: 'direct' (the client sends a full copy to each peer), 'relay'
    (one copy to a peer of S, which forwards it), or 'split' (the client sends
    1/t of each message to each peer, which forwards its part to the others).
  * Each issuing peer has one evaluation unit (FIFO); every peer of S evaluates
    C1 (T1 seconds) and C2 (T2 seconds).
  * Issuing peers alternate between online periods (exponential or Weibull)
    and offline periods (exponential), with availability AVAIL. A peer that goes
    offline stops working on its sessions and drops its queued jobs. The client
    notices TIMEOUT seconds after the departure and restarts with a new set.
  * A session that completes yields a token with probability P_SUCC; otherwise
    the client restarts.
"""
import math, random
import simpy


class Cfg:
    def __init__(self, **kw):
        self.n = 20; self.t = 5
        self.T1 = 2.0; self.T2 = 2.0          # s, evaluation per round on each peer of S
        self.Tc = 5.0                         # s, user work between the rounds (incl. pi_2)
        self.Tfin = 0.0042                    # s, user's final decryption (measured)
        self.S1 = 88e6; self.S2 = 13e6        # bytes, user messages
        self.P = 0.285e6                      # bytes, one partial decryption
        self.Bp = 100e6 / 8; self.Bc = 20e6 / 8   # bytes/s, uplinks of peers and clients
        self.RTT_MIN = 0.010; self.RTT_MAX = 0.300; self.JIT = 0.002
        self.P_SUCC = 0.865                   # measured p_8, ML-DSA-44
        self.mode = 'split'                   # 'direct', 'relay' or 'split'
        self.M_on = None                      # mean online time (s); None = no churn
        self.on_dist = 'exp'                  # 'exp' or 'weibull'
        self.shape = 0.5                      # Weibull shape
        self.avail = 0.95
        self.TIMEOUT = 2.0
        self.policy = 'random'                # 'random', 'least' or 'oldest'
        self.__dict__.update(kw)


class Node:
    def __init__(self, env, xy, bw):
        self.xy = xy; self.up = simpy.PriorityResource(env, 1); self.bw = bw; self.ub = 0.0


class Peer(Node):
    def __init__(self, env, xy, bw):
        super().__init__(env, xy, bw)
        self.cpu = simpy.Resource(env, 1); self.online = True; self.epoch = 0
        self.since = 0.0; self.busy = 0.0; self.watch = []; self.pending = 0.0


class Sim:
    def __init__(self, cfg, seed):
        self.c = cfg; self.rng = random.Random(seed); self.env = simpy.Environment()
        self.peers = [Peer(self.env, (self.rng.random(), self.rng.random()), cfg.Bp) for _ in range(cfg.n)]
        self.sessions = []; self.tokens = []
        if cfg.M_on:
            for p in self.peers:
                self.env.process(self.churn(p))

    # ---------------- network ----------------
    def owd(self, a, b):
        d = math.dist(a.xy, b.xy) / math.sqrt(2)
        return (self.c.RTT_MIN + (self.c.RTT_MAX - self.c.RTT_MIN) * d) / 2 + self.rng.expovariate(1 / self.c.JIT)

    def alive(self, node, ep):
        return not isinstance(node, Peer) or node.epoch == ep

    def send(self, src, dst, size, ev, sess=None, prio=1):
        """prio 0: partial decryptions (sent first); prio 1: bulk data of user messages."""
        ep = getattr(src, 'epoch', 0)
        src.ub += size
        with src.up.request(priority=prio) as r:
            yield r
            if not self.alive(src, ep) or (sess and sess['aborted']):
                src.ub -= size
                return
            yield self.env.timeout(size / src.bw)
            src.ub -= size
        if not self.alive(src, ep):
            return
        yield self.env.timeout(self.owd(src, dst))
        if not ev.triggered:
            ev.succeed()

    def disseminate(self, client, S, size, evs, sess):
        """Deliver one user message of `size` bytes to all peers of S; evs[i] fires at S[i]."""
        env, c = self.env, self.c
        if c.mode == 'direct':
            for d, e in zip(S, evs):
                env.process(self.send(client, d, size, e, sess))
        elif c.mode == 'relay':
            first = env.event()
            env.process(self.send(client, S[0], size, first, sess))
            yield first
            evs[0].succeed()
            for d, e in zip(S[1:], evs[1:]):
                env.process(self.send(S[0], d, size, e, sess))
        else:  # split
            t = len(S); part = size / t
            got = {(i, j): env.event() for i in range(t) for j in range(t)}  # part j at peer i
            def peer_parts(i):
                first = got[(i, i)]
                yield first
                for k in range(t):
                    if k != i:
                        env.process(self.send(S[i], S[k], part, got[(k, i)], sess))
            for i in range(t):
                env.process(self.send(client, S[i], part, got[(i, i)], sess))
                env.process(peer_parts(i))
            def done(i):
                yield simpy.AllOf(env, [got[(i, j)] for j in range(t)])
                evs[i].succeed()
            for i in range(t):
                env.process(done(i))
        yield env.timeout(0)

    # ---------------- churn ----------------
    def on_time(self):
        c = self.c
        if c.on_dist == 'weibull':
            scale = c.M_on / math.gamma(1 + 1 / c.shape)
            return self.rng.weibullvariate(scale, c.shape)
        return self.rng.expovariate(1 / c.M_on)

    def churn(self, p):
        c = self.c
        m_off = c.M_on * (1 - c.avail) / c.avail
        if self.rng.random() > c.avail:
            p.online = False
            yield self.env.timeout(self.rng.expovariate(1 / m_off))
            p.online = True; p.since = self.env.now
        while True:
            yield self.env.timeout(self.on_time())
            p.online = False; p.epoch += 1
            for ev in p.watch:
                if not ev.triggered:
                    ev.succeed()
            p.watch = []
            yield self.env.timeout(self.rng.expovariate(1 / m_off))
            p.online = True; p.since = self.env.now

    # ---------------- protocol ----------------
    def work(self):
        """Work (s) that one session gives each peer of S: evaluation plus uplink time."""
        c = self.c
        fwd = {'direct': 0.0, 'relay': (c.t - 1) * (c.S1 + c.S2) / c.t, 'split': (c.t - 1) * (c.S1 + c.S2) / c.t}[c.mode]
        return c.T1 + c.T2 + (fwd + (c.t + 1) * c.P) / c.Bp

    def load(self, p):
        """Work announced by a peer for the sessions it has accepted and not finished."""
        return p.pending

    def choose(self):
        on = [p for p in self.peers if p.online]
        t = self.c.t
        if len(on) < t:
            return None
        if self.c.policy == 'least':
            self.rng.shuffle(on); on.sort(key=self.load); return on[:t]
        if self.c.policy == 'oldest':
            on.sort(key=lambda p: p.since); return on[:t]
        return self.rng.sample(on, t)

    def compute(self, p, T, ep, sess):
        with p.cpu.request() as r:
            yield r
            if p.epoch != ep or sess['aborted']:   # dropped job
                return False
            yield self.env.timeout(T)
            p.busy += T
        return p.epoch == ep

    def peer_proc(self, p, S, client, m1, m2, p1c, p1p, p2, sess):
        env, c = self.env, self.c
        ep = p.epoch
        yield m1
        ok = yield env.process(self.compute(p, c.T1, ep, sess))
        if not ok:
            return
        env.process(self.send(p, client, c.P, p1c, sess, 0))
        others = [q for q in S if q is not p]
        for q in others:
            env.process(self.send(p, q, c.P, p1p[(p, q)], sess, 0))
        yield m2
        yield simpy.AllOf(env, [p1p[(q, p)] for q in others])
        if p.epoch != ep:
            return
        ok = yield env.process(self.compute(p, c.T2, ep, sess))
        if ok:
            env.process(self.send(p, client, c.P, p2, sess, 0))

    def session(self, client, S):
        env, c = self.env, self.c
        t0 = env.now
        fail = env.event(); sess = {'aborted': False}; w = self.work()
        for p in S:
            p.watch.append(fail); p.pending += w
        m1 = [env.event() for _ in S]; m2 = [env.event() for _ in S]
        p1c = [env.event() for _ in S]; p2 = [env.event() for _ in S]
        p1p = {(a, b): env.event() for a in S for b in S if a is not b}
        for i, p in enumerate(S):
            env.process(self.peer_proc(p, S, client, m1[i], m2[i], p1c[i], p1p, p2[i], sess))
        env.process(self.disseminate(client, S, c.S1, m1, sess))
        r = yield simpy.AllOf(env, p1c) | fail
        if fail.triggered:
            self.unwatch(S, fail); sess['aborted'] = True
            for p in S: p.pending -= w
            yield env.timeout(c.TIMEOUT); return False, env.now - t0
        yield env.timeout(c.Tc)
        env.process(self.disseminate(client, S, c.S2, m2, sess))
        r = yield simpy.AllOf(env, p2) | fail
        if fail.triggered:
            self.unwatch(S, fail); sess['aborted'] = True
            for p in S: p.pending -= w
            yield env.timeout(c.TIMEOUT); return False, env.now - t0
        self.unwatch(S, fail)
        for p in S: p.pending -= w
        yield env.timeout(c.Tfin)
        return True, env.now - t0

    def unwatch(self, S, ev):
        for p in S:
            if ev in p.watch:
                p.watch.remove(ev)

    def client_proc(self):
        env, c = self.env, self.c
        client = Node(env, (self.rng.random(), self.rng.random()), c.Bc)
        t_req = env.now; n_sess = 0
        while True:
            S = self.choose()
            if S is None:
                yield env.timeout(1.0); continue
            n_sess += 1
            ok, dur = yield env.process(self.session(client, S))
            self.sessions.append((ok, dur))
            if ok and self.rng.random() < c.P_SUCC:
                self.tokens.append((env.now - t_req, n_sess))
                return

    def warm(self):
        return 10 * self.c.M_on if self.c.M_on else 0.0

    def sequential_clients(self, k):
        def run():
            yield self.env.timeout(self.warm())
            for i in range(k):
                yield self.env.process(self.client_proc())
        self.env.run(until=self.env.process(run()))

    def poisson_clients(self, lam, k):
        def run():
            procs = []
            yield self.env.timeout(self.warm())
            for i in range(k):
                yield self.env.timeout(self.rng.expovariate(lam))
                procs.append(self.env.process(self.client_proc()))
            yield simpy.AllOf(self.env, procs)
        self.env.run(until=self.env.process(run()))


def capacity(c):
    """Upper bounds on the token rate (tokens/s): evaluation units and peer uplinks."""
    cpu = c.n * c.P_SUCC / (c.t * (c.T1 + c.T2))
    S = c.S1 + c.S2
    fwd = {'direct': 0.0, 'relay': (c.t - 1) * S, 'split': (c.t - 1) * S}[c.mode]
    per_session = fwd + c.t * (c.t + 1) * c.P
    bw = c.n * c.Bp * c.P_SUCC / per_session
    return cpu, bw
