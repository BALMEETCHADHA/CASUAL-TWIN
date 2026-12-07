"""
Accuracy report for CausalTwin.   python evaluate.py            (AI4I data + simulated plant)
                                  python evaluate.py --csv path/to/file.csv
Part A  Prediction quality on a held-out 20% test set (accuracy, precision, recall, F1, ROC-AUC).
Part B  Causal quality vs KNOWN ground truth (only possible on synthetic/simulated data):
        edge precision/recall, what-if error vs naive ML, recommendation validity.
"""
import argparse, os
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from causaltwin import run_pipeline, what_if_table, plant, ai4i
from causaltwin.core import featurize

AI4I_TRUE_EDGES = {("air_temp", "process_temp")} | {(v, "failure") for v in
                   ["air_temp", "process_temp", "rpm", "torque", "tool_wear", "type_code"]}
PLANT_TRUE_EDGES = {("ambient", "pump_speed"), ("ambient", "motor_temp"), ("pump_speed", "coolant_flow"),
                    ("load", "coolant_flow"), ("coolant_flow", "motor_temp"), ("load", "motor_temp"),
                    ("motor_temp", "casing_temp"), ("load", "vibration"), ("bearing_wear", "vibration"),
                    ("motor_temp", "failure"), ("vibration", "failure")}
out = []
def say(s=""):
    print(s); out.append(s)


def edge_scores(found, true):
    tp = len(found & true); p = tp / max(len(found), 1); r = tp / max(len(true), 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def causal_block(R, true_edges, pct):
    twin, naive, ctx, truth, spec = R["twin"], R["naive"], R["ctx"], R["truth"], R["spec"]
    p, r, f = edge_scores(R["edges"], true_edges)
    say(f"  Edge discovery vs true graph : precision {p:.0%}, recall {r:.0%}, F1 {f:.0%}")
    say(f"    missed : {sorted(true_edges - R['edges'])}")
    say(f"    extra  : {sorted(R['edges'] - true_edges)}")
    if truth is None:
        return
    t = what_if_table(twin, naive, ctx, pct, truth)
    t = t[t.variable != "type_code"]
    e_c = (t.causal_twin - t.ground_truth).abs().mean(); e_n = (t.naive_ml - t.ground_truth).abs().mean()
    say(f"  What-if error ({pct:+.0%} on each variable, mean abs error in risk points):")
    say(f"    causal twin = {e_c:.2f} pts   |   naive ML = {e_n:.2f} pts   ->  twin is {e_n / max(e_c, 1e-9):.1f}x more accurate")
    tgt = spec.risk_target
    _, best, _ = twin.recommend(ctx, tgt)
    if best:
        tr = truth(ctx, best[1])
        say(f"  Recommendation {best[1]}: predicted {twin.risk(ctx, best[1]):.1%}, TRUE risk {tr:.1%} "
            f"(target {tgt:.0%}) -> {'VALID' if tr <= tgt + 0.05 else 'NOT valid'}")
    else:
        say("  No feasible recommendation inside actuator limits.")


def predictive_block(df, spec):
    tr, te = train_test_split(df, test_size=0.2, random_state=42, stratify=df[spec.target])
    R = run_pipeline(dict(df=tr.reset_index(drop=True), spec=spec, truth=None, real=False, note=""))
    tw = R["twin"]
    p = tw.model.predict_proba(featurize(te, spec, tw.fpa))[:, 1]
    y = te[spec.target].values; yhat = (p >= 0.5).astype(int)
    base_acc = 1 - y.mean()
    say(f"  Train rows {len(tr):,} | test rows {len(te):,} | failures in test {int(y.sum())} ({y.mean():.1%})")
    say(f"  Accuracy  : {accuracy_score(y, yhat):.2%}   (a model that always says 'no failure' scores {base_acc:.2%})")
    say(f"  Precision : {precision_score(y, yhat, zero_division=0):.2%}   Recall: {recall_score(y, yhat):.2%}   F1: {f1_score(y, yhat):.2%}")
    say(f"  ROC-AUC   : {roc_auc_score(y, p):.3f}   PR-AUC: {average_precision_score(y, p):.3f}")
    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    say(f"  Confusion : TN={tn} FP={fp} FN={fn} TP={tp}")


ap = argparse.ArgumentParser(); ap.add_argument("--csv"); ap.add_argument("--skip-plant", action="store_true")
a = ap.parse_args()

B = ai4i.load(a.csv) if a.csv else ai4i.load()
say("=" * 70); say(f"DATASET: {B['note']}"); say("=" * 70)
say("\nPART A - Failure-prediction quality (held-out test set)")
predictive_block(B["df"], B["spec"])
say("\nPART B - Causal quality")
R = run_pipeline(B)
if B["truth"] is None:
    say("  Real/uploaded data has no ground-truth interventions, so causal accuracy cannot be scored.")
    say("  Discovered edges (stability):")
    for e in sorted(R["edges"]):
        say(f"    {e[0]:>13} -> {e[1]:<13} {R['conf'].get(e, 0):.0%}")
else:
    causal_block(R, AI4I_TRUE_EDGES, B["spec"].whatif_pct)
if not a.skip_plant:
    say("\n" + "=" * 70); say("SIMULATED PLANT (time-series with drift; truth known)"); say("=" * 70)
    causal_block(run_pipeline(plant.load()), PLANT_TRUE_EDGES, plant.SPEC.whatif_pct)
os.makedirs("outputs", exist_ok=True)
open("outputs/evaluation_report.txt", "w", encoding="utf-8").write("\n".join(out))
say("\nSaved outputs/evaluation_report.txt")
