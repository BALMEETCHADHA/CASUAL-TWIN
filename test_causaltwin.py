"""Automated checks.  python test_causaltwin.py   (takes ~1-2 min)"""
import numpy as np
from causaltwin import run_pipeline, plant, ai4i

ok = lambda c, m: print(("PASS  " if c else "FAIL  ") + m) or c
res = []

# ---- 1. Simulated plant: we KNOW the truth, so the twin must recover it
R = run_pipeline(plant.load()); tw, ctx, spec, truth = R["twin"], R["ctx"], R["spec"], R["truth"]
E = R["edges"]
res.append(ok(("motor_temp", "failure") in E, "plant: motor_temp is found as a cause of failure"))
res.append(ok(("casing_temp", "failure") not in E, "plant: casing_temp (a symptom) is NOT a cause"))
res.append(ok(("pump_speed", "coolant_flow") in E and ("coolant_flow", "motor_temp") in E,
              "plant: chain pump_speed -> coolant_flow -> motor_temp discovered"))
res.append(ok(("load", "coolant_flow") in R["drift"]["appeared"], "plant: drift (new edge load->coolant_flow) detected"))
base = tw.risk(ctx)
res.append(ok(abs(base - truth(ctx, {})) < 0.08, f"plant: risk {base:.1%} close to truth {truth(ctx, {}):.1%}"))
res.append(ok(abs(base - tw.risk(ctx, {"casing_temp": -.07})) < 0.005, "plant: changing casing_temp does nothing"))
res.append(ok(tw.risk(ctx, {"pump_speed": -.07}) > base, "plant: LOWERING pump speed raises risk (correct sign)"))
b, best, _ = tw.recommend(ctx, 0.05)
res.append(ok(best is not None and truth(ctx, best[1]) < 0.08, f"plant: recommendation {best[1] if best else None} truly works (truth {truth(ctx, best[1]):.1%})"))

# ---- 2. AI4I format: loader + pipeline on the stand-in (and on any CSV you put in data/)
B = ai4i.load()
R2 = run_pipeline(B); t2, c2 = R2["twin"], R2["ctx"]
res.append(ok(("rpm", "failure") in R2["edges"] and ("torque", "failure") in R2["edges"], "ai4i: rpm & torque are causes of failure"))
res.append(ok(("air_temp", "process_temp") in R2["edges"], "ai4i: air_temp -> process_temp edge found"))
if B["truth"]:
    nv = R2["naive"]
    causal = t2.risk(c2) - t2.risk(c2, {"air_temp": -.05}); naive = nv.risk(c2) - nv.risk(c2, {"air_temp": -.05})
    res.append(ok(naive > causal + 0.05, f"ai4i: naive ML wrongly credits air_temp ({naive*100:.1f} pts) vs causal ({causal*100:.1f} pts)"))
    bb, best2, _ = t2.recommend(c2, 0.15)
    res.append(ok(best2 is not None and B["truth"](c2, best2[1]) < 0.2, "ai4i: recommendation validated against failure rules"))
print(f"\n{sum(res)}/{len(res)} checks passed")
