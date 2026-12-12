"""Experiment 3: re-observe a moved landmark, then test memory in a second blank."""
import numpy as np
import matplotlib.pyplot as plt
from environment import scenario, TEST_SEED
from experiment_tools import COLORS, TrialMetrics, distances, options, predict, run, save_figure, style

NAME = "experiment3_update"
COUNTS = range(1,6)
WINDOW = 8
TOLERANCE = 0.15


def measure(models, n, fov):
    metrics = TrialMetrics(n)
    for count in COUNTS:
        for moved in (True, False):
            cond = ("moved_" if moved else "static_") + str(count)
            data = scenario(n, TEST_SEED+2, mode="update", evidence=count, moved=moved, fov=fov)
            pred, _ = predict(models, data)
            pred = {k:data.target(v) for k,v in pred.items()}
            target_world = data.target(data.world)
            # Fixed readout of the GRU state at the end of the initial A-viewing period.
            pred["frozen"] = np.broadcast_to(pred["gru"][:,5:6], target_world.shape)
            start = 10 + count
            for model in ("frame","hold","gru","frozen"):
                p = pred[model]
                error = distances(p,target_world)
                blank = error[:,start:start+WINDOW]
                metrics.add("update",cond,model,"second_blank_error",0,blank)
                metrics.add("update",cond,model,"stable_fraction",0,(blank < TOLERANCE).all(axis=1))
                # Compare to the original landmark while it was still visible.
                metrics.add("update",cond,model,"initial_A_error",0,distances(p[:,5],target_world[:,0]))
                # Diagnostic only: distance to the target before the first updated observation.
                metrics.add("update",cond,model,"pre_evidence_error",0,error[:,9])
                for j in range(count):
                    metrics.add("update",cond,model,"visible_error",j+1,error[:,10+j])
                for j in range(WINDOW):
                    metrics.add("update",cond,model,"second_blank_curve",j+1,blank[:,j])
                if moved:
                    old = distances(p[:,start:start+WINDOW],target_world[:,0:1])
                    metrics.add("update",cond,model,"closer_to_B",0,blank < old)
    return metrics


def plot(summary, out, models, n, fov):
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.45),constrained_layout=True)
    names = {"gru":"Updating GRU","frozen":"Frozen state","hold":"Last observation"}
    for key,label in names.items():
        yy = [summary["update","moved_5",key,"pre_evidence_error",0][0]]
        yy += [summary["update","moved_5",key,"visible_error",i][0] for i in range(1,6)]
        yy += [summary["update","moved_5",key,"second_blank_curve",i][0] for i in range(1,9)]
        a.plot(range(10,24),yy,color=COLORS[key],label=label,lw=1.9,marker=".",ms=4)
        rate = [100*summary["update","moved_"+str(i),key,"stable_fraction",0][0] for i in COUNTS]
        b.plot(list(COUNTS),rate,color=COLORS[key],label=label,lw=1.9,marker="o",ms=4)
    a.axvspan(10.5,15.5,color="#dceee8",zorder=-1)
    a.set_yscale("log")
    style(a,"Trial frame (B visible at frames 11–15)","Distance to B (log scale)","Updating after five new observations")
    a.legend(frameon=False,fontsize=8)
    b.axhline(80,color="0.5",lw=1,ls="--")
    b.set(xticks=list(COUNTS),ylim=(-3,103))
    style(b,"Frames of evidence at B","Trials within tolerance (%)","Accuracy throughout the second blank")
    b.legend(frameon=False,fontsize=8)
    save_figure(fig,out/"update.png")


if __name__ == "__main__":
    run(NAME, measure, plot, options(__doc__))

