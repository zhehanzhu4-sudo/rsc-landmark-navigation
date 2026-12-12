"""Run the matched 1..32 cue experiment, paired contrasts and landmark audit after evaluate.py."""
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from environment import scenario, TEST_SEED, TRAIN_SEED, RESULTS
from experiment_tools import load_models, distances, predict, write_csv, COLORS, save_figure, style
from experiment3_update import WINDOW, TOLERANCE
from train import encode_observations, DEFAULT_SEEDS

N = 512
MAX_CUES = 32
GROUP_RATE = 0.80
VISIBLE_WINDOW = 3
MODELS = ("frame", "hold", "frozen", "gru")
OUTPUT = RESULTS / "strict_protocol"


@torch.inference_mode()
def cue_sweep(models, moved, fov):
    total = 10 + MAX_CUES + WINDOW
    data = scenario(N, TEST_SEED+2, "update", evidence=MAX_CUES, moved=moved,
                    fov=fov, length=total)
    x = torch.from_numpy(data.target(data.x))
    truth = data.target(data.world)
    assert x[:,10:10+MAX_CUES,4].bool().all() and not x[:,6:10,4].any()
    frame, _, memory = models
    pred = frame(x).numpy()
    sequence = encode_observations(frame, x)
    recurrent, h = memory(sequence)
    recurrent = recurrent.numpy()
    # Every branch uses exactly the first k real cues, then eight blank inputs.
    # Flatten trial and branch for a single GRU call with independent hidden states.
    h0 = h[:,10:10+MAX_CUES].reshape(N*MAX_CUES,-1).unsqueeze(0).contiguous()
    blank_out, _ = memory.gru(torch.zeros(N*MAX_CUES,WINDOW,3),h0)
    blank_gru = memory.readout(blank_out).reshape(N,MAX_CUES,WINDOW,2).numpy()
    ends = 10 + np.arange(MAX_CUES)
    blank_times = ends[:,None] + np.arange(1,WINDOW+1)
    blank_x = x[:,blank_times].clone()
    blank_x[...,:2] = 0
    blank_x[...,4] = 0
    frozen = recurrent[:,5:6]
    blank_predictions = dict(gru=blank_gru, frame=frame(blank_x).numpy(),
                             hold=pred[:,ends,None], frozen=frozen[:,:,None])
    visible_predictions = dict(gru=recurrent[:,ends], frame=pred[:,ends], hold=pred[:,ends],
                               frozen=np.broadcast_to(frozen,(N,MAX_CUES,2)))
    pre = dict(frame=pred[:,9], hold=pred[:,5], frozen=frozen[:,0], gru=recurrent[:,9])
    origin = dict(gru=recurrent[:,5], frozen=frozen[:,0], frame=pred[:,5], hold=pred[:,5])
    arrays = {}
    for key in MODELS:
        err = distances(blank_predictions[key],truth[:,blank_times])
        stable = np.all(err < TOLERANCE, axis=2)
        first = np.where(stable.any(1),stable.argmax(1)+1,MAX_CUES+1)
        arrays[key+"_initial"] = distances(origin[key],truth[:,5])
        arrays[key+"_pre"] = distances(pre[key],truth[:,9])
        arrays[key+"_visible"] = distances(visible_predictions[key],truth[:,ends])
        within = arrays[key+"_visible"] < TOLERANCE
        vis_pass = np.zeros_like(within)
        for t in range(VISIBLE_WINDOW-1,MAX_CUES):
            vis_pass[:,t] = within[:,t-VISIBLE_WINDOW+1:t+1].all(1)
        arrays[key+"_visible_pass"] = vis_pass
        arrays[key+"_visible_first"] = np.where(vis_pass.any(1),vis_pass.argmax(1)+1,MAX_CUES+1)
        arrays[key+"_blank"] = err
        arrays[key+"_pass"] = stable
        arrays[key+"_first"] = first
    arrays["target_id"] = data.target_id
    return arrays


def prefix_checks(raw, seed, moved):
    label = "moved_" if moved else "static_"
    with np.load(RESULTS/"experiment3_update"/("trials_%d.npz"%seed)) as old:
        for k in range(1,6):
            for key in MODELS:
                legacy = "update__%s%d__%s__" % (label,k,key)
                np.testing.assert_allclose(raw[key+"_blank"][:,k-1].mean(1),
                                           old[legacy+"second_blank_error__0"],atol=2e-6)
                np.testing.assert_array_equal(raw[key+"_pass"][:,k-1],old[legacy+"stable_fraction__0"])


def landmark_audit(models, seed, fov, rows, angle_rows, traces):
    cases = [("rotation", "rotation", {}), ("walking","walk",{}),
             ("normal","visible",{}), ("short","gap",dict(gap=5)),
             ("long","gap",dict(gap=10)),("lasting","lasting",{}),
             ("moved_5","update",dict(evidence=5)),("static_5","update",dict(evidence=5,moved=False))]
    for cond, mode, args in cases:
        ex = 1 if mode in ("rotation","walk") else 3 if mode=="update" else 2
        s = scenario(N,TEST_SEED+ex-1,mode,fov=fov,**args)
        pred,_ = predict(models,s)
        visible = s.x[...,4].astype(bool)
        keys = {1:("frame","no_heading"),2:("frame","hold","gru"),
                3:("frame","hold","gru","frozen")}[ex]
        if ex == 3:
            pred["frozen"] = np.broadcast_to(pred["gru"][:,5:6],s.world.shape)
        for key in keys:
            error = distances(pred[key],s.world)
            if mode=="rotation":
                world_vec = s.world-s.position[:,:,None]
                rel = np.arctan2(world_vec[...,1],world_vec[...,0])-s.theta[:,:,None]
                bearing = np.rad2deg(np.arctan2(np.sin(rel),np.cos(rel)))
                limits = np.linspace(-fov/2,fov/2,5)
                for i,(left,right) in enumerate(zip(limits[:-1],limits[1:])):
                    mask = visible & (bearing>=left) & ((bearing<right) if i<3 else (bearing<=right))
                    counts = mask.sum((1,2))
                    per_trial = (error*mask).sum((1,2))/counts.clip(min=1)
                    angle_rows.append((seed,key,left,right,int(counts.sum()),per_trial[counts>0].mean()))
            for j in range(5):
                if ex==1:
                    sel = visible[:,:,j]
                    count = sel.sum(1)
                    kept = count>0
                    scores = ((error[:,:,j]*sel).sum(1)/count.clip(min=1))[kept]
                else:
                    interval = {"normal":slice(6,16),"short":slice(6,11),"long":slice(6,16),
                                "lasting":slice(6,32),"moved_5":slice(15,23),"static_5":slice(15,23)}[cond]
                    scores = error[s.target_id==j,interval,j].mean(1)
                rows.append((ex,cond,key,seed,j+1,len(scores),float(scores.mean())))
        # Representative traces: one trial per randomized target ID, all five landmarks.
        if seed==DEFAULT_SEEDS[0]:
            samples = [np.flatnonzero(s.target_id==j)[0] for j in range(5)]
            traces[cond+"_trial_indices"] = np.asarray(samples)
            traces[cond+"_target_id"] = s.target_id[samples]+1
            traces[cond+"_world"] = s.world[samples]
            traces[cond+"_visible"] = visible[samples]
            for key in keys:
                traces[cond+"_"+key] = pred[key][samples]


def training_counts():
    s = scenario(1024,TRAIN_SEED)
    changed = (s.world!=s.world[:,0:1]).any(-1)
    observed = s.x[...,4].astype(bool)
    return dict(supervised=int(s.usable.sum()),supervised_after_move=int((changed & s.usable).sum()),
                moved_tracks=int(changed.any(1).sum()),
                moved_then_seen_tracks=int((changed&observed).any(1).sum()))


def paired_contrasts():
    contrasts = [
        ("E1 rot: heading minus no heading","experiment1_rotation","rotation__visible__frame__error__0",
         "rotation__visible__no_heading__error__0"),
        ("E1 rot: heading minus no heading (spread)","experiment1_rotation","rotation__visible__frame__spread__0",
         "rotation__visible__no_heading__spread__0"),
        ("E2 blank 10: GRU minus frame","experiment2_occlusion","occlusion__long__gru__error__10",
         "occlusion__long__frame__error__10"),
        ("E2 blank 10: GRU minus hold","experiment2_occlusion","occlusion__long__gru__error__10",
         "occlusion__long__hold__error__10"),
        ("E3 5 cues: GRU minus frozen","experiment3_update","update__moved_5__gru__second_blank_error__0",
         "update__moved_5__frozen__second_blank_error__0"),
        ("E3 5 cues: GRU minus hold","experiment3_update","update__moved_5__gru__second_blank_error__0",
         "update__moved_5__hold__second_blank_error__0")]
    rng = np.random.default_rng(728)
    idx = rng.integers(0,N,(4000,N))
    rows = []
    for name, folder, a, b in contrasts:
        vals = []
        for seed in DEFAULT_SEEDS:
            with np.load(RESULTS/folder/("trials_%d.npz"%seed)) as raw:
                vals.append(raw[a]-raw[b])
        trial_avg = np.mean(vals,axis=0,dtype=np.float64)
        ci = np.quantile(trial_avg[idx].mean(1),[.025,.975])
        rows.append((name,trial_avg.mean(),*ci))
    write_csv(OUTPUT/"paired_effects.csv",["contrast","difference","ci025","ci975"],rows)


def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=True)
    groups, rows, first_rows, landmarks, angle_rows, traces = {}, [], [], [], [], {}
    for seed in DEFAULT_SEEDS:
        models, config = load_models(RESULTS,seed)
        landmark_audit(models,seed,config["fov"],landmarks,angle_rows,traces)
        for moved, cond in [(True,"moved"),(False,"static")]:
            raw = cue_sweep(models,moved,config["fov"])
            prefix_checks(raw,seed,moved)
            np.savez_compressed(OUTPUT/("cue_%s_%d.npz"%(cond,seed)),**raw)
            for key in MODELS:
                for endpoint, suffix in [("retained","_first"),("visible","_visible_first")]:
                    groups.setdefault((cond,key,endpoint),[]).append(raw[key+suffix])
                for k in range(MAX_CUES):
                    blank = raw[key+"_blank"][:,k]
                    rows.append((cond,key,seed,k+1,raw[key+"_initial"].mean(),raw[key+"_pre"].mean(),
                                 raw[key+"_visible"][:,k].mean(),blank.mean(),blank[:,-1].mean(),
                                 raw[key+"_pass"][:,k].mean(),raw[key+"_visible_pass"][:,k].mean()))
        print("Completed matched sweep and ID audit for seed",seed,flush=True)
    write_csv(OUTPUT/"by_landmark.csv",["experiment","condition","model","seed","landmark_id","n_trials","error"],landmarks)
    write_csv(OUTPUT/"by_view_angle.csv",["seed","model","left_deg","right_deg","observations","error"],angle_rows)
    np.savez_compressed(OUTPUT/"example_predictions.npz",**traces)
    names = ["condition","model","seed","cues","old_A","pre_evidence","visible","blank_mean","blank_last",
             "pass_rate","visible_pass_rate"]
    write_csv(OUTPUT/"cue_by_seed.csv",names,rows)
    values = {}
    for cond,key,seed,k,*nums in rows:
        values.setdefault((cond,key,k),[]).append(nums)
    curves = {k:np.mean(v,axis=0,dtype=np.float64) for k,v in values.items()}
    write_csv(OUTPUT/"cue_summary.csv",names[:2]+names[3:],
              ((*k,*v) for k,v in curves.items()))
    for (cond,key,endpoint),seeds in groups.items():
        first = np.concatenate(seeds)
        col = -2 if endpoint=="retained" else -1
        rates = np.array([curves[cond,key,k][col] for k in range(1,MAX_CUES+1)])
        crossed = np.flatnonzero(rates >= GROUP_RATE)
        median = int(np.sort(first)[(len(first)-1)//2])
        first_rows.append((cond,key,endpoint,len(first),np.mean(first>MAX_CUES),
                           str(median) if median<=MAX_CUES else ">32",
                           str(crossed[0]+1) if len(crossed) else ">32"))
    write_csv(OUTPUT/"time_to_stability.csv",
              ["condition","model","endpoint","model_trial_pairs","never_by_32","median_first_pass","first_80pct_count"],first_rows)
    paired_contrasts()
    (OUTPUT/"protocol.json").write_text(json.dumps(dict(n_test=N, seeds=DEFAULT_SEEDS,
        max_cues=MAX_CUES,blank_window=WINDOW,visible_window=VISIBLE_WINDOW,tolerance=TOLERANCE,group_threshold=GROUP_RATE,
        training_counts=training_counts()),indent=2),encoding="utf-8")
    fig,(a,b)=plt.subplots(1,2,figsize=(9,3.2),constrained_layout=True)
    ks = np.arange(1,MAX_CUES+1)
    for key,label in [("gru","GRU"),("hold","Last observation"),("frozen","Frozen A"),("frame","Current frame")]:
        a.plot(ks,[curves["moved",key,int(k)][2] for k in ks],label=label,color=COLORS[key])
        b.plot(ks,[100*curves["moved",key,int(k)][-2] for k in ks],label=label,color=COLORS[key])
    b.axhline(80,color="0.4",ls="--",lw=1)
    style(a,"Consecutive observations at B","Distance to B","Estimate while B is visible")
    style(b,"Consecutive observations at B","Passing trials (%)","Eight subsequent blank frames")
    a.legend(frameon=False,fontsize=8,ncol=2)
    b.set_ylim(-3,103)
    save_figure(fig,OUTPUT/"cue_sweep.png")


if __name__=="__main__":
    main()
