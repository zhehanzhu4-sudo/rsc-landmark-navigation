import numpy as np
import matplotlib.pyplot as plt

def figures(summary, path):
    colors = dict(frame="#32588b",no_heading="#967443",hold="#df832f",gru="#138276",frozen="#895889",probe="#4d79a1")
    def series(ax, keys, model, label):
        means = np.array([summary[k][0] for k in keys])
        sd = np.array([summary[k][1] for k in keys])
        x = [k[-1] for k in keys]
        ax.plot(x,means,label=label,color=colors[model],lw=2)
        ax.fill_between(x,means-sd,means+sd,color=colors[model],alpha=0.13)
    fig, axs = plt.subplots(1,3,figsize=(13.5,4.8),constrained_layout=True)
    labels = [("frame","With heading"),("no_heading","No heading")]
    ax = axs[0]
    for j,(key,label) in enumerate(labels):
        vals = [summary["rotation","visible",key,m,0] for m in ("error","spread")]
        ax.bar(np.arange(2)+(j-0.5)*0.36,[v[0] for v in vals],width=.34,color=colors[key],label=label)
        for i,(v,s) in enumerate(vals):
            ax.text(i+(j-0.5)*.36,v+.025,"{:.2f}".format(v),ha="center",fontsize=9)
    ax.set(xticks=[0,1],xticklabels=["Position error","Across-view\nspread"],title="1   Rotation",ylabel="Distance (model units)")
    ax = axs[1]
    for key,label in [("frame","Current frame"),("gru","GRU"),("hold","Last observation")]:
        ks = [("occlusion","lasting",key,"error",k) for k in range(1,27)]
        series(ax,ks,key,label)
    ax.set(xlabel="Consecutive hidden frames",ylabel="Position error",title="2   Landmark hidden",ylim=(0,None))
    ax = axs[2]
    for key,label in [("frozen","Frozen GRU"),("gru","Updating GRU"),("hold","Last observation")]:
        evidence_frames = range(1,6)
        means = [summary["update","moved_"+str(e),key,"second_blank_error",0][0] for e in evidence_frames]
        ax.plot(evidence_frames,means,marker="o",lw=2,color=colors[key],label=label)
    ax.set(xticks=list(range(1,6)),xlabel="Visible frames at B before second blank",ylabel="Error during second blank",title="3   Landmark moved",ylim=(0,None))
    for ax in axs:
        ax.legend(frameon=False,fontsize=8,loc="best")
        ax.grid(axis="y",alpha=0.15)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
    fig.savefig(path / "experiments.png",dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.7,3.9),constrained_layout=True)
    for key,label in [("probe","Independent linear probe"),("gru","Trained coordinate output")]:
        ks = [("occlusion","lasting",key,"error",k) for k in range(1,27)]
        series(ax,ks,key,label)
    ax.set(xlabel="Consecutive hidden frames",ylabel="Position error (model units)",
           title="Landmark position decoded from GRU state",ylim=(0,None))
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=0.2)
    fig.savefig(path / "probe.png",dpi=160)
    plt.close(fig)
