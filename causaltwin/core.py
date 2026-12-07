"""
CausalTwin core engine (dataset-agnostic).

ingest -> discover (PC + tiers, sliding windows, bootstrap stability)
       -> fit structural equations -> do()-simulation (counterfactuals)
       -> minimal-cost recommendation -> confidence + explanation
"""
import itertools
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class Spec:
    """Everything dataset-specific lives here."""
    name: str
    sensors: list
    target: str
    tiers: dict                      # coarse time/role order: 0=context, 1=actuators ... target highest
    actuators: dict                  # name -> (max decrease %, max increase %, cost per 1%)
    derived: dict = field(default_factory=dict)   # name -> (inputs, fn(df)->Series): KNOWN physics features
    nonlinear_target: bool = False   # True: target parents by GBM permutation importance + GBM mechanism
    window: int = 2000
    stride: int = 500
    final_rows: int = None           # rows used for the final twin (None = all)
    alpha: float = 0.05
    min_stab: float = 0.6
    ctx_mode: str = "last"           # "last" rows or "top_risk" rows as the current operating state
    ctx_n: int = 300
    max_fit_rows: int = 20000        # big data: discovery/fit on a representative subsample
    max_windows: int = 12            # big data: cap number of drift windows
    risk_target: float = 0.03
    whatif_pct: float = -0.07


# ----------------------------------------------------------------------------- ingestion
def ingest(sensor_streams, event_log, target, freq="1min", horizon="5min"):
    """Merge sensor streams of different sampling rates + an event log onto one grid."""
    grid = pd.concat([s.resample(freq).mean().interpolate(limit=5) for s in sensor_streams.values()],
                     axis=1, keys=sensor_streams.keys()).dropna()
    lab = pd.Series(0, index=grid.index)
    for ts in event_log["ts"]:
        lab[(lab.index >= ts - pd.Timedelta(horizon)) & (lab.index <= ts)] = 1
    grid[target] = lab
    return grid


def featurize(df, spec, avail):
    """Raw columns in `avail` + every derived physics feature whose inputs are all available."""
    X = df[list(avail)].copy()
    for n, (inp, fn) in spec.derived.items():
        if all(i in avail for i in inp):
            X[n] = fn(df)
    return X


# ----------------------------------------------------------------------------- discovery
def _pcorr(C, i, j, S):
    idx = [i, j] + list(S)
    P = np.linalg.pinv(C[np.ix_(idx, idx)])
    return -P[0, 1] / np.sqrt(abs(P[0, 0] * P[1, 1]) + 1e-12)


def pc_discover(df, spec, alpha=None, max_cond=3):
    """PC skeleton (Fisher-z), orientation by tiers -> v-structures -> Meek R1."""
    alpha = alpha or spec.alpha
    names = list(df.columns); p = len(names); n = len(df)
    C = np.corrcoef(df.values.T)
    adj = ~np.eye(p, dtype=bool); sep = {}
    for l in range(max_cond + 1):
        for i, j in itertools.combinations(range(p), 2):
            if not adj[i, j]:
                continue
            for a, b in ((i, j), (j, i)):
                nb = [k for k in range(p) if adj[a, k] and k != b]
                for S in itertools.combinations(nb, l):
                    r = np.clip(_pcorr(C, a, b, S), -.9999, .9999)
                    z = abs(.5 * np.log((1 + r) / (1 - r))) * np.sqrt(max(n - len(S) - 3, 1))
                    if 2 * (1 - norm.cdf(z)) > alpha:
                        adj[i, j] = adj[j, i] = False
                        sep[(i, j)] = sep[(j, i)] = set(S)
                        break
                if not adj[i, j]:
                    break
    D = np.zeros((p, p), bool); tier = [spec.tiers[c] for c in names]
    for i, j in itertools.combinations(range(p), 2):
        if adj[i, j] and tier[i] != tier[j]:
            lo, hi = (i, j) if tier[i] < tier[j] else (j, i)
            D[lo, hi] = True
    und = lambda a, b: adj[a, b] and not D[a, b] and not D[b, a]
    for i, j in itertools.combinations(range(p), 2):
        if adj[i, j]:
            continue
        for k in range(p):
            if adj[i, k] and adj[j, k] and k not in sep.get((i, j), set()):
                for a in (i, j):
                    if und(a, k):
                        D[a, k] = True
    changed = True
    while changed:
        changed = False
        for a, b, c in itertools.permutations(range(p), 3):
            if D[a, b] and und(b, c) and not adj[a, c]:
                D[b, c] = True; changed = True
    for i, j in itertools.combinations(range(p), 2):
        if und(i, j):
            D[i, j] = True
    E = {(names[i], names[j]) for i in range(p) for j in range(p) if D[i, j]}
    # actuators are independently settable by the operator -> no edges between them
    return {e for e in E if not (e[0] in spec.actuators and e[1] in spec.actuators)}


def _gbm():
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_depth=4,
                                          min_samples_leaf=20, random_state=0)


def target_parents(df, spec, boots=12, seed=0, thr=0.003):
    """Non-linear parents of the target: bootstrap + out-of-bag permutation importance (log-loss)."""
    r = np.random.default_rng(seed); n = len(df); cnt = {v: 0 for v in spec.sensors}
    for _ in range(boots):
        idx = r.integers(0, n, n); tr = df.iloc[idx]
        te = df.iloc[np.setdiff1d(np.arange(n), idx)[:3000]]
        m = _gbm().fit(featurize(tr, spec, spec.sensors), tr[spec.target])

        def ll(d):
            p = np.clip(m.predict_proba(featurize(d, spec, spec.sensors))[:, 1], 1e-6, 1 - 1e-6)
            y = d[spec.target].values
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        base = ll(te)
        for v in spec.sensors:
            t = te.copy(); t[v] = r.permutation(t[v].values)
            if ll(t) - base > thr:
                cnt[v] += 1
    return {v: c / boots for v, c in cnt.items()}


def _edges_of(d, spec, boots, minstab):
    cols = spec.sensors + ([] if spec.nonlinear_target else [spec.target])
    E = pc_discover(d[cols], spec)
    if spec.nonlinear_target:
        E |= {(v, spec.target) for v, s in target_parents(d, spec, boots).items() if s >= minstab}
    return E


def _recent(df, spec):
    d = df.iloc[-spec.final_rows:] if spec.final_rows else (df if spec.nonlinear_target else df.iloc[-spec.window:])
    if len(d) > spec.max_fit_rows:                       # representative subsample, keeps time order
        d = d.sample(spec.max_fit_rows, random_state=0).sort_index()
    return d


def dynamic_graph(df, spec, boots=20, seed=0):
    """Edge sets on sliding windows (history/drift) + bootstrap stability on the latest data."""
    hist = []
    stride = max(spec.stride, (len(df) - spec.window) // spec.max_windows)
    for st in range(0, len(df) - spec.window + 1, stride):
        w = df.iloc[st:st + spec.window]
        hist.append((df.index[st + spec.window - 1], _edges_of(w, spec, 3, 0.5)))
    last = _recent(df, spec)
    E = _edges_of(last, spec, boots, 0.6)
    r = np.random.default_rng(seed); cnt = {}
    cols = spec.sensors + ([] if spec.nonlinear_target else [spec.target])
    for _ in range(boots):
        b = last[cols].iloc[r.integers(0, len(last), len(last))]
        for e in pc_discover(b, spec):
            cnt[e] = cnt.get(e, 0) + 1
    conf = {e: c / boots for e, c in cnt.items()}
    if spec.nonlinear_target:
        conf.update({(v, spec.target): s for v, s in target_parents(last, spec, boots).items() if s > 0})
    return hist, E, conf


def drift_report(hist):
    old, new = hist[0][1], hist[-1][1]
    return {"appeared": sorted(new - old), "disappeared": sorted(old - new),
            "first_seen": {e: str(next(t for t, E in hist if e in E)) for e in new - old}}


# ----------------------------------------------------------------------------- the twin
class CausalTwin:
    def __init__(self, spec, edges):
        self.spec = spec
        self.g = nx.DiGraph(list(edges))
        self.g.add_nodes_from(spec.sensors + [spec.target])
        self.order = list(nx.topological_sort(self.g))

    def _model(self):
        if self.spec.nonlinear_target:
            return _gbm()
        return make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=3000))

    def fit(self, df):
        T = self.spec.target
        self.coef, self.icpt = {}, {}
        for v in self.order:
            pa = list(self.g.predecessors(v))
            if v == T:
                self.fpa = pa
                self.model = self._model().fit(featurize(df, self.spec, pa), df[T])
            elif pa:
                A = np.c_[np.ones(len(df)), df[pa].values]
                b = np.linalg.lstsq(A, df[v].values, rcond=None)[0]
                self.icpt[v], self.coef[v] = b[0], dict(zip(pa, b[1:]))
        return self

    def _pred(self, v, vals):
        return self.icpt[v] + sum(c * vals[p] for p, c in self.coef[v].items())

    def risk(self, ctx, do=None, per_row=False):
        """P(failure) under do({node: fractional change}); abduction-action-prediction."""
        do = do or {}
        S = self.spec
        obs = {v: ctx[v].values.astype(float) for v in S.sensors}
        res = {v: obs[v] - self._pred(v, obs) for v in self.coef}
        new = {}
        for v in self.order:
            if v == S.target:
                continue
            if v in do:
                new[v] = obs[v] * (1 + do[v])
            elif v in self.coef:
                new[v] = self._pred(v, new) + res[v]
            else:
                new[v] = obs[v]
        p = self.model.predict_proba(featurize(pd.DataFrame(new), S, self.fpa))[:, 1]
        return p if per_row else float(p.mean())

    def _candidates(self, step):
        """Cost-annotated lever combinations: 1-2 levers on the full grid, 3 levers on a coarse grid."""
        A = self.spec.actuators
        full = {k: [v for v in range(int(lo), int(hi) + 1, step) if v != 0] for k, (lo, hi, _) in A.items()}
        coarse = {k: v[::max(1, int(round(6 / step)))] for k, v in full.items()}
        cands = []
        for k in (1, 2, 3):
            grids = full if k < 3 else coarse
            for combo in itertools.combinations(A, k):
                for vals in itertools.product(*[grids[c] for c in combo]):
                    cands.append((sum(abs(v) * A[c][2] for c, v in zip(combo, vals)),
                                  {c: v / 100 for c, v in zip(combo, vals)}))
        cands.sort(key=lambda x: x[0])
        return cands

    def recommend(self, ctx, target, step=2):
        """Cheapest lever combination that brings mean risk <= target."""
        base = self.risk(ctx)
        cands = self._candidates(step)
        best = next(((c, d) for c, d in cands if self.risk(ctx, d) <= target), None)
        best_single = None
        if best and len(best[1]) > 1:                       # cheap separate search over single levers only
            best_single = next(((c, d) for c, d in cands if len(d) == 1 and self.risk(ctx, d) <= target), None)
        elif best:
            best_single = best
        return base, best, best_single

    def closest(self, ctx, step=2):
        """If the target is unreachable: the lowest risk the available levers can achieve."""
        res = min(((self.risk(ctx, do), cost, do) for cost, do in self._candidates(max(step, 4))), key=lambda x: (x[0], x[1]))
        return res[2], res[1], res[0]            # do, cost, risk

    def explain(self, lever):
        return [" -> ".join(p) for p in nx.all_simple_paths(self.g, lever, self.spec.target)]


class NaiveML:
    """What a conventional predictive model says when you 'just change the feature'."""
    def __init__(self, spec):
        self.spec = spec

    def fit(self, df):
        S = self.spec
        self.m = (_gbm() if S.nonlinear_target else
                  make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=3000)))
        self.m.fit(featurize(df, S, S.sensors), df[S.target])
        return self

    def risk(self, ctx, do=None):
        x = ctx[self.spec.sensors].copy().astype(float)
        for k, v in (do or {}).items():
            x[k] = x[k] * (1 + v)
        return float(self.m.predict_proba(featurize(x, self.spec, self.spec.sensors))[:, 1].mean())


def bootstrap_effect(df, ctx, edges, spec, do, B=15, seed=1):
    r = np.random.default_rng(seed); eff = []
    for _ in range(B):
        t = CausalTwin(spec, edges).fit(df.iloc[r.integers(0, len(df), len(df))])
        eff.append(t.risk(ctx) - t.risk(ctx, do))
    return np.percentile(eff, [5, 50, 95])


def what_if_table(twin, naive, ctx, pct, truth_fn=None):
    rows = []
    base_c, base_n = twin.risk(ctx), naive.risk(ctx)
    base_t = truth_fn(ctx, {}) if truth_fn else None
    for v in twin.spec.sensors:
        row = {"variable": v, "change": f"{pct:+.0%}",
               "causal_twin": (base_c - twin.risk(ctx, {v: pct})) * 100,
               "naive_ml": (base_n - naive.risk(ctx, {v: pct})) * 100}
        if truth_fn:
            row["ground_truth"] = (base_t - truth_fn(ctx, {v: pct})) * 100
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- pipeline + plots
def run_pipeline(bundle, boots=20):
    df, spec = bundle["df"], bundle["spec"]
    hist, edges, conf = dynamic_graph(df, spec, boots)
    edges = {e for e in edges if conf.get(e, 0) >= spec.min_stab}
    fit_df = _recent(df, spec)
    twin = CausalTwin(spec, edges).fit(fit_df)
    naive = NaiveML(spec).fit(fit_df)
    if spec.ctx_mode == "last":
        ctx = df.iloc[-spec.ctx_n:]
    else:
        rk = twin.risk(df, per_row=True)          # machines in the fixable danger band (30-95% risk)
        band = np.where((rk >= 0.3) & (rk <= 0.95))[0]
        pool = band if len(band) >= 30 else np.arange(len(df))
        ctx = df.iloc[pool[np.argsort(-rk[pool])[:spec.ctx_n]]]
    return dict(bundle, hist=hist, edges=edges, conf=conf, twin=twin, naive=naive, ctx=ctx,
                fit_df=fit_df, drift=drift_report(hist))


def plot_graph(twin, conf, ax):
    spec, G = twin.spec, twin.g
    tiers = {}
    for n in G:
        tiers.setdefault(spec.tiers[n], []).append(n)
    pos = {}
    for t, ns in tiers.items():
        for i, n in enumerate(ns):
            pos[n] = (t * 2.2, -(i - (len(ns) - 1) / 2) * 1.5)
    colors = ["#e74c3c" if n == spec.target else "#3498db" if n in spec.actuators else "#bdc3c7" for n in G]
    nx.draw_networkx(G, pos, ax=ax, node_color=colors, node_size=2600, font_size=7, arrowsize=18,
                     width=[1 + 4 * conf.get(e, .5) for e in G.edges], connectionstyle="arc3,rad=0.08")
    ax.set_title("Discovered causal graph (blue = actuators, red = failure, width = stability)")
    ax.axis("off")
