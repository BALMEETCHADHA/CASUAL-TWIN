"""Command-line demo.  python run_demo.py --data ai4i   |   python run_demo.py --data plant"""
import argparse, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from causaltwin import run_pipeline, what_if_table, bootstrap_effect, plot_graph
from causaltwin import plant, ai4i

ap = argparse.ArgumentParser(); ap.add_argument("--data", default="ai4i", choices=["ai4i", "plant"])
ap.add_argument("--target", type=float, default=None, help="failure-risk target for the recommendation")
a = ap.parse_args()
R = run_pipeline((ai4i if a.data == "ai4i" else plant).load())
spec, twin, ctx, truth = R["spec"], R["twin"], R["ctx"], R["truth"]
print(f"== {spec.name} ==\n{R['note']}\nrows={len(R['df'])}  failure rate={R['df'][spec.target].mean():.2%}")
print("\n[1] Discovered causal graph (bootstrap stability):")
for e in sorted(R["edges"]):
    print(f"    {e[0]:>13} -> {e[1]:<13} {R['conf'].get(e, 0):.0%}")
print("    drift appeared:", R["drift"]["appeared"], "| disappeared:", R["drift"]["disappeared"])
base = twin.risk(ctx)
print(f"\n[2] Current state ({len(ctx)} rows): twin risk = {base:.1%}" + (f" | ground truth {truth(ctx, {}):.1%}" if truth else ""))
tab = what_if_table(twin, R["naive"], ctx, spec.whatif_pct, truth)
print(f"\n[3] WHAT-IF {spec.whatif_pct:+.0%} on each variable (risk reduction, pts)\n{tab.round(2).to_string(index=False)}")
target = a.target or spec.risk_target
_, best, single = twin.recommend(ctx, target)
print(f"\n[4] RECOMMENDATION (risk <= {target:.0%}):")
if best:
    cost, do = best
    lo, med, hi = bootstrap_effect(R["fit_df"], ctx, R["edges"], spec, do)
    print("    " + " and ".join(f"{k} {v:+.0%}" for k, v in do.items()), f"(cost {cost:.0f})")
    print(f"    predicted risk {base:.1%} -> {twin.risk(ctx, do):.1%}" + (f" | truth -> {truth(ctx, do):.1%}" if truth else ""))
    print(f"    90% CI of reduction: [{lo*100:.1f}, {hi*100:.1f}] pts")
    for k in do:
        print(f"    causal path of {k}:", "; ".join(twin.explain(k)) or "none")
    if single:
        print("    best single lever:", single[1])
else:
    print("    no feasible intervention inside actuator limits")
fig, ax = plt.subplots(1, 2, figsize=(15, 6)); plot_graph(twin, R["conf"], ax[0])
cols = [c for c in ("causal_twin", "naive_ml", "ground_truth") if c in tab]
tab.set_index("variable")[cols].plot.bar(ax=ax[1]); ax[1].set_ylabel("risk reduction (pts)")
ax[1].set_title("Correlation vs intervention"); plt.tight_layout()
out = f"outputs/results_{a.data}.png"; plt.savefig(out, dpi=140); print("\nSaved", out)
