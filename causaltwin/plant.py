"""Simulated plant with a KNOWN causal structure (ground truth for validation)."""
import numpy as np
import pandas as pd
from .core import Spec

SENSORS = ["ambient", "load", "bearing_wear", "pump_speed", "coolant_flow",
           "motor_temp", "vibration", "casing_temp"]
N, SEED = 8000, 0
SPEC = Spec(
    name="Simulated plant", sensors=SENSORS, target="failure",
    tiers={"ambient": 0, "load": 0, "bearing_wear": 0, "pump_speed": 1, "coolant_flow": 2,
           "motor_temp": 2, "vibration": 2, "casing_temp": 2, "failure": 3},
    actuators={"pump_speed": (-30, 30, 1.0), "load": (-30, 0, 3.0)},
    window=2000, stride=500, final_rows=2000, ctx_mode="last", ctx_n=300,
    risk_target=0.03, whatif_pct=-0.07)


def simulate_plant(n=N, seed=SEED, do=None):
    do = do or {}
    r = np.random.default_rng(seed)
    s = lambda k, v: v * (1 + do.get(k, 0.0))
    amb = np.zeros(n); ld = np.zeros(n); bw = np.zeros(n)
    amb[0], ld[0], bw[0] = 25, 60, 2.5
    for t in range(1, n):
        amb[t] = 25 + .95 * (amb[t-1] - 25) + r.normal(0, 1.2)
        ld[t] = 60 + .90 * (ld[t-1] - 60) + r.normal(0, 4)
        bw[t] = 2.5 + .98 * (bw[t-1] - 2.5) + r.normal(0, .08)
    amb[-500:] += 12                                   # heat-wave at the end
    ambient, load, wear = s("ambient", amb), s("load", ld), s("bearing_wear", bw)
    pump = s("pump_speed", 50 + .8 * (amb - 25) + r.normal(0, 3, n))     # operators react to heat (confounding)
    fouling = np.arange(n) >= int(.6 * n)              # regime change -> new edge load->coolant
    cool = s("coolant_flow", .6 * pump - .25 * (load - 60) * fouling + r.normal(0, 2, n))
    mt = s("motor_temp", 40 + .3 * load + 1.0 * ambient - 1.0 * cool + r.normal(0, 1.5, n))
    case = s("casing_temp", .9 * mt + r.normal(0, 3, n))                 # effect of temp: correlated, NOT causal
    vib = s("vibration", .03 * load + .5 * wear + r.normal(0, .3, n))
    p = 1 / (1 + np.exp(-(-20 + .3 * mt + .5 * vib)))
    df = pd.DataFrame(dict(ambient=ambient, load=load, bearing_wear=wear, pump_speed=pump,
                           coolant_flow=cool, motor_temp=mt, vibration=vib, casing_temp=case))
    df["failure"] = (r.random(n) < p).astype(int)
    df["true_p"] = p
    df.index = pd.date_range("2026-01-01", periods=n, freq="min")
    return df


def load():
    raw = simulate_plant()
    truth = lambda ctx, do: simulate_plant(N, SEED, do)["true_p"].loc[ctx.index].mean()
    return dict(df=raw[SENSORS + ["failure"]], raw=raw, spec=SPEC, truth=truth, real=False,
                note="Simulated plant with known ground-truth causal structure (used to validate the twin).")
