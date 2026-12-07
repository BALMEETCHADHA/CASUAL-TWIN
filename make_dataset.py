import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
n = 10_000
types = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
air_temp = np.clip(300.0 + np.cumsum(rng.normal(0, 0.15, size=n)), 295.0, 305.0)
process_temp = air_temp + 10.0 + rng.normal(0, 1.0, size=n)
rpm = np.clip(rng.normal(1550, 180, size=n), 1150, 2800).round().astype(int)
torque = np.clip(rng.normal(40.0, 10.0, size=n), 3.5, 76.0).round(1)

wear_step = np.where(types == "H", 5, np.where(types == "M", 3, 2))
tool_wear = np.mod(np.cumsum(wear_step + rng.integers(0, 2, size=n)), 245).astype(int)

twf = (tool_wear >= 200).astype(int)
hdf = (((process_temp - air_temp) < 8.6) & (rpm < 1380)).astype(int)
power = torque * (2 * np.pi * rpm / 60.0)
pwf = ((power < 3500) | (power > 9000)).astype(int)
osf = ((tool_wear * torque) > 11000).astype(int)
rnf = (rng.random(n) < 0.001).astype(int)
machine_failure = ((twf + hdf + pwf + osf + rnf) > 0).astype(int)

df = pd.DataFrame({
    "UDI": np.arange(1, n + 1),
    "Product ID": [f"{t}{10000 + i}" for i, t in enumerate(types)],
    "Type": types,
    "Air temperature [K]": air_temp.round(1),
    "Process temperature [K]": process_temp.round(1),
    "Rotational speed [rpm]": rpm,
    "Torque [Nm]": torque,
    "Tool wear [min]": tool_wear,
    "Machine failure": machine_failure,
    "TWF": twf,
    "HDF": hdf,
    "PWF": pwf,
    "OSF": osf,
    "RNF": rnf,
})

os.makedirs("data/samples", exist_ok=True)
out_path = "data/samples/fresh_train_10k.csv"
df.to_csv(out_path, index=False)
print(f"Saved {len(df)} rows to {out_path} | Failure rate: {machine_failure.mean():.2%}")