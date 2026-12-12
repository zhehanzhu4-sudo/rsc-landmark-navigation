"""Visible-world localization and egocentric tracking under rotation and translation."""
import numpy as np
import matplotlib.pyplot as plt
from environment import scenario, TEST_SEED, rotate
from experiment_tools import COLORS, TrialMetrics, distances, options, predict, run, save_figure, style

NAME = "experiment1_rotation"
NAMES = {"frame":"MLP + heading","no_heading":"MLP without heading","geometry":"Analytic geometry"}


def bearing_error(v, target):
    cross = v[...,0]*target[...,1]-v[...,1]*target[...,0]
    dot = (v*target).sum(-1)
    return np.rad2deg(np.abs(np.arctan2(cross,dot)))


def measure(models,n,fov):
    metrics = TrialMetrics(n)
    for mode,cond in (("rotation","visible"),("walk","walking")):
        seq = scenario(n,TEST_SEED,mode=mode,fov=fov)
        pred,_ = predict(models,seq)
        visible = seq.x[...,4].astype(bool)
        pred["geometry"] = rotate(seq.x[...,:2],seq.theta[...,None])+seq.position[:,:,None,:]
        count = visible.sum(axis=(1,2))
        assert (count>0).all()
        for key in NAMES:
            p = pred[key]
            center = (p*visible[...,None]).sum(1)/visible.sum(1).clip(min=1)[...,None]
            for metric,d in (("error",distances(p,seq.world)),("spread",distances(p,center[:,None]))):
                metrics.add("rotation",cond,key,metric,0,(d*visible).sum(axis=(1,2))/count)
        metrics.add("rotation",cond,"sensor","visible_fraction",0,visible.mean(axis=(1,2)))
        known = np.maximum.accumulate(visible, axis=1)
        for key in ("frame","gru","hold"):
            d = distances(pred[key],seq.world)
            metrics.add("rotation",cond,key,"seen_map_error",0,
                        (d*known).sum(axis=(1,2))/known.sum(axis=(1,2)))
        # Target starts in sight in every trial. Both strategies receive the same observations.
        z = seq.target(seq.x)[...,:2]
        seen = seq.target(visible)
        idx = np.maximum.accumulate(np.where(seen,np.arange(z.shape[1])[None,:],0),axis=1)
        stale = z[np.arange(n)[:,None],idx]
        current_body = rotate(seq.target(seq.world)-seq.position,-seq.theta)
        tracked = rotate(seq.target(pred["gru"])-seq.position,-seq.theta)
        stored = rotate(seq.target(pred["hold"])-seq.position,-seq.theta)
        for key,est in (("gru",tracked),("hold",stored),("last_body",stale)):
            metrics.add("rotation",cond,key,"bearing_deg",0,bearing_error(est,current_body))
    return metrics


def plot(summary,out,models,n,fov):
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    conds=["visible","walking"]
    for j,(k,label) in enumerate(NAMES.items()):
        a.bar(np.arange(2)+(j-1)*.24,[summary["rotation",c,k,"error",0][0] for c in conds],
              width=.22,color=COLORS[k],label=label)
    for j,(k,label) in enumerate([("last_body","Last body vector"),("hold","Last world estimate + pose"),
                                  ("gru","GRU map + pose")]):
        b.bar(np.arange(2)+(j-1)*.24,[summary["rotation",c,k,"bearing_deg",0][0] for c in conds],
              width=.22,label=label)
    for ax in (a,b):
        ax.set_xticks([0,1],["Turn only","Walk + turn"])
        ax.legend(frameon=False,fontsize=8)
    style(a,"","World-coordinate error","Across visible landmark observations")
    style(b,"","Mean angle error (degrees)","Tracking one landmark across all frames")
    save_figure(fig,out/"rotation.png")


if __name__=="__main__":
    run(NAME,measure,plot,options(__doc__))
