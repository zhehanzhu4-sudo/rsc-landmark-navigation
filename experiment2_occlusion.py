"""Experiment 2: compare continuous vision, blank intervals and the return of a static cue."""
import numpy as np
import matplotlib.pyplot as plt
from environment import scenario, TEST_SEED, TRAIN_SEED
from experiment_tools import COLORS, TrialMetrics, distances, options, predict, run, save_figure, style

NAME = "experiment2_occlusion"
NAMES = {"frame": "Current frame", "hold": "Last observation", "gru": "GRU", "probe": "Linear probe"}


def with_intercept(x):
    return np.concatenate((x, np.ones((*x.shape[:-1],1))),axis=-1)


def fit_probe(models, fov):
    # Independent reference sample. In every row the network input is currently blank.
    data = scenario(768, TRAIN_SEED+1000, mode="lasting", fov=fov)
    _, h = predict(models, data)
    h = data.target(h)
    design = with_intercept(h[:,6:]).reshape(-1, h.shape[-1]+1)
    y = data.target(data.world)[:,6:].reshape(-1,2)
    penalty = np.eye(design.shape[-1])*1e-3
    penalty[-1,-1] = 0
    return np.linalg.solve(design.T @ design + penalty, design.T @ y)


def measure(models, n, fov):
    metrics = TrialMetrics(n)
    probe = fit_probe(models, fov)
    settings = [("normal","visible",0),("short","gap",5),("long","gap",10),("lasting","lasting",26)]
    for cond, mode, duration in settings:
        data = scenario(n, TEST_SEED+1, mode=mode, gap=duration, fov=fov)
        pred, h = predict(models, data)
        pred = {k:data.target(v) for k,v in pred.items()}
        pred["probe"] = with_intercept(data.target(h)) @ probe
        target_world = data.target(data.world)
        # Compare each trial to its own last fully observed memory state.
        state = data.target(h)
        drift = distances(state, state[:,5:6])
        for t in range(5,32):
            metrics.add("occlusion",cond,"gru","hidden_l2_from_frame6",t+1,drift[:,t])
        for model in NAMES:
            error = distances(pred[model], target_world)
            # Every condition gets a common, absolute (one-based) time axis.
            for t in range(32):
                metrics.add("occlusion",cond,model,"trial_curve",t+1,error[:,t])
            for j in range(duration):
                metrics.add("occlusion",cond,model,"error",j+1,error[:,6+j])
            if mode == "gap":
                for j in range(5):
                    metrics.add("recovery",cond,model,"error",j+1,error[:,6+duration+j])
    return metrics


def plot(summary, out, models, n, fov):
    fig, axes = plt.subplots(1,2,figsize=(9,3.45),constrained_layout=True)
    a,b = axes
    for key in ["frame","hold","gru","probe"]:
        means = [summary["occlusion","lasting",key,"error",t][0] for t in range(1,27)]
        a.plot(range(1,27),means,label=NAMES[key],color=COLORS[key],lw=1.9)
    a.set_yscale("log")
    style(a,"Consecutive hidden frames","Mean distance (log scale)","Landmark absent until the end")
    a.legend(frameon=False,fontsize=8,ncol=2)
    for cond,label,color in [("normal","Always visible","#315e91"),("short","5-frame blank","#bd7227"),
                             ("long","10-frame blank","#007e71"),("lasting","No return","#88517d")]:
        y = [summary["occlusion",cond,"gru","trial_curve",t][0] for t in range(1,33)]
        b.plot(range(1,33),y,label=label,color=color,lw=1.7)
    for x in (7,12,17):
        b.axvline(x,color="0.72",lw=.7,ls=":")
    style(b,"Trial frame (1-based)","Mean distance","GRU before, during and after a blank")
    b.legend(frameon=False,fontsize=7.6,ncol=2)
    save_figure(fig,out/"occlusion.png")


if __name__ == "__main__":
    run(NAME, measure, plot, options(__doc__))

