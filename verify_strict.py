"""Check saved statistics and compare the branch implementation to ordinary full-sequence inference."""
import csv
import numpy as np
import torch

from environment import scenario, RESULTS, TEST_SEED
from experiment_tools import load_models, distances
from strict_protocol import (OUTPUT,N,MAX_CUES,WINDOW,TOLERANCE,VISIBLE_WINDOW,DEFAULT_SEEDS,
                             MODELS,GROUP_RATE,prefix_checks)
from train import encode_observations


def rows(name):
    with (OUTPUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    table = {(r["condition"],r["model"],int(r["seed"]),int(r["cues"])):r for r in rows("cue_by_seed.csv")}
    summary = {(r["condition"],r["model"],int(r["cues"])):r for r in rows("cue_summary.csv")}
    times = {(r["condition"],r["model"],r["endpoint"]):r for r in rows("time_to_stability.csv")}
    for cond,moved in (("moved",True),("static",False)):
        firsts = {}
        for seed in DEFAULT_SEEDS:
            (frame,_,memory),conf = load_models(RESULTS,seed)
            with np.load(OUTPUT/("cue_%s_%d.npz"%(cond,seed))) as raw:
                prefix_checks(raw,seed,moved)
                for k in (8,16,32):
                    s = scenario(N,TEST_SEED+2,"update",evidence=k,moved=moved,fov=conf["fov"],
                                 length=10+MAX_CUES+WINDOW)
                    x = torch.from_numpy(s.target(s.x))
                    observed = x[:,:,4].bool().numpy()
                    assert observed[:,:6].all() and observed[:,10:10+k].all()
                    assert not observed[:,6:10].any() and not observed[:,10+k:].any()
                    g,_ = memory(encode_observations(frame,x))
                    section = slice(10+k,10+k+WINDOW)
                    err = distances(g.numpy()[:,section],s.target(s.world)[:,section])
                    np.testing.assert_allclose(raw["gru_blank"][:,k-1],err,atol=3e-6)
                for key in MODELS:
                    blank = raw[key+"_blank"]
                    vis = raw[key+"_visible"]
                    assert blank.shape==(N,MAX_CUES,WINDOW) and np.isfinite(blank).all()
                    passed = (blank<TOLERANCE).all(2)
                    np.testing.assert_array_equal(raw[key+"_pass"],passed)
                    vis_pass = np.zeros_like(passed)
                    for i in range(VISIBLE_WINDOW-1,MAX_CUES):
                        vis_pass[:,i]=(vis[:,i+1-VISIBLE_WINDOW:i+1]<TOLERANCE).all(1)
                    for tag,flags in (("visible",vis_pass),("retained",passed)):
                        first=np.where(flags.any(1),flags.argmax(1)+1,MAX_CUES+1)
                        firsts.setdefault((key,tag),[]).extend(first)
                    for i in range(MAX_CUES):
                        r = table[cond,key,seed,i+1]
                        vals = [raw[key+"_initial"].mean(),raw[key+"_pre"].mean(),vis[:,i].mean(),
                                blank[:,i].mean(),blank[:,i,-1].mean(),passed[:,i].mean(),vis_pass[:,i].mean()]
                        cols = ["old_A","pre_evidence","visible","blank_mean","blank_last","pass_rate","visible_pass_rate"]
                        np.testing.assert_allclose(vals,[float(r[c]) for c in cols],atol=1e-7)
        for key in MODELS:
            for k in range(1,MAX_CUES+1):
                for c in cols:
                    means = [float(table[cond,key,s,k][c]) for s in DEFAULT_SEEDS]
                    np.testing.assert_allclose(np.mean(means),float(summary[cond,key,k][c]),atol=1e-8)
            for tag,c in (("visible","visible_pass_rate"),("retained","pass_rate")):
                r = times[cond,key,tag]
                first = np.array(firsts[key,tag])
                np.testing.assert_allclose((first>MAX_CUES).mean(),float(r["never_by_32"]))
                median = np.sort(first)[(len(first)-1)//2]
                assert r["median_first_pass"] == (str(median) if median<=MAX_CUES else ">32")
                cross = [k for k in range(1,MAX_CUES+1) if float(summary[cond,key,k][c])>=GROUP_RATE]
                assert r["first_80pct_count"] == (str(cross[0]) if cross else ">32")
    by_id = rows("by_landmark.csv")
    for ex,cond,key,seed in {(r["experiment"],r["condition"],r["model"],r["seed"]) for r in by_id}:
        group = [r for r in by_id if (r["experiment"],r["condition"],r["model"],r["seed"])==(ex,cond,key,seed)]
        assert sorted(int(r["landmark_id"]) for r in group)==[1,2,3,4,5]
        assert sum(int(r["n_trials"]) for r in group)==(5*N if ex=="1" else N)
    print("Verified cue curves, held-out event counts, censoring, landmark groups and independent sequential replay.")


if __name__=="__main__":
    main()
