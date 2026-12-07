"""
AI4I 2020 Predictive Maintenance dataset adapter (UCI, 10,000 CNC machine records).

Real file  : data/ai4i2020.csv  (run `python get_data.py` to download it)
Fallback   : a synthetic stand-in with the SAME schema and the SAME published failure rules
             (HDF/PWF/OSF/TWF/RNF), so everything runs offline and ground truth is checkable.
"""
import os
import numpy as np
import pandas as pd
from .core import Spec

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_PATH = os.path.join(HERE, "data", "ai4i2020.csv")
SENSORS = ["type_code", "air_temp", "process_temp", "rpm", "torque", "tool_wear"]
RENAME = {"Type": "type_code", "Air temperature [K]": "air_temp", "Process temperature [K]": "process_temp",
          "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque", "Tool wear [min]": "tool_wear",
          "Machine failure": "failure"}

# KNOWN physics (from the dataset documentation) -> engineered features for the failure mechanism
DERIVED = {
    "power": (["torque", "rpm"], lambda d: d["torque"] * d["rpm"] * 2 * np.pi / 60),
    "temp_diff": (["process_temp", "air_temp"], lambda d: d["process_temp"] - d["air_temp"]),
    "strain": (["tool_wear", "torque"], lambda d: d["tool_wear"] * d["torque"]),
}
SPEC = Spec(
    name="AI4I 2020 (CNC machines)", sensors=SENSORS, target="failure",
    tiers={"type_code": 0, "air_temp": 0, "tool_wear": 0, "rpm": 1, "torque": 1, "process_temp": 2, "failure": 3},
    actuators={"rpm": (-30, 30, 1.0), "torque": (-30, 30, 1.0),
               "tool_wear": (-100, 0, 0.3)},   # tool replacement resets wear (-100% = new tool)
    derived=DERIVED, nonlinear_target=True,
    window=3000, stride=1000, final_rows=None, ctx_mode="top_risk", ctx_n=300,
    risk_target=0.10, whatif_pct=-0.05)


def _rules_prob(c):
    power = c["torque"] * c["rpm"] * 2 * np.pi / 60
    hdf = ((c["process_temp"] - c["air_temp"]) < 8.6) & (c["rpm"] < 1380)
    pwf = (power < 3500) | (power > 9000)
    thr = np.select([c["type_code"] == 0, c["type_code"] == 1], [11000, 12000], 13000)
    osf = (c["tool_wear"] * c["torque"]) > thr
    twf = np.where(c["tool_wear"] >= 200, 0.03, 0.0)
    det = (hdf | pwf | osf).astype(float)
    return 1 - (1 - det) * (1 - twf) * (1 - 0.001)


def synthetic_standin(n=10000, seed=7):
    r = np.random.default_rng(seed)
    typ = r.choice([0, 1, 2], n, p=[.6, .3, .1])
    air = np.zeros(n); air[0] = 300
    for t in range(1, n):
        air[t] = 300 + .995 * (air[t-1] - 300) + r.normal(0, .2)
    proc = air + 10 + r.normal(0, 1.0, n)
    torque = np.clip(r.normal(40, 10, n), 3, None)
    rpm = np.clip(1538 - 15.7 * (torque - 40) + r.normal(0, 87, n), 1100, None)
    wear = np.clip(np.round(r.gamma(2.2, 45, n)), 0, 253)
    df = pd.DataFrame(dict(type_code=typ, air_temp=air, process_temp=proc, rpm=rpm, torque=torque, tool_wear=wear))
    p = _rules_prob(df)
    df["failure"] = (r.random(n) < p).astype(int)
    return df


def truth(ctx, do):
    """Exact failure probability of the context rows under do() - using the published rules."""
    c = ctx[SENSORS].copy().astype(float)
    air_new = c["air_temp"] * (1 + do.get("air_temp", 0)); shift = air_new - c["air_temp"]
    c["air_temp"] = air_new
    c["process_temp"] = (c["process_temp"] + shift) * (1 + do.get("process_temp", 0))
    for k in ("rpm", "torque", "tool_wear"):
        c[k] = c[k] * (1 + do.get(k, 0))
    return float(_rules_prob(c).mean())


def load(path=None):
    path = path or REAL_PATH
    if os.path.exists(path):
        d = pd.read_csv(path).rename(columns=RENAME)
        d["type_code"] = d["type_code"].map({"L": 0, "M": 1, "H": 2}).fillna(d["type_code"])
        df = d[SENSORS + ["failure"]].astype(float).reset_index(drop=True)
        df["failure"] = df["failure"].astype(int)
        is_default = os.path.abspath(path) == os.path.abspath(REAL_PATH)
        note = ("REAL AI4I 2020 dataset (UCI). No ground-truth intervention labels exist for real data." if is_default
                else f"Uploaded dataset ({len(df):,} rows, AI4I format). Treated as external data: no ground truth available.")
        return dict(df=df, spec=SPEC, truth=None, real=is_default, note=note)
    df = synthetic_standin()
    return dict(df=df, spec=SPEC, truth=truth, real=False,
                note="Synthetic stand-in with the AI4I schema & published failure rules (real file not found: "
                     "run `python get_data.py`). Ground truth is available for validation.")
