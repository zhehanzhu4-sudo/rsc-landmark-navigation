"""Evaluate the five experiments on fixed paired scenes. Run from any working directory."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from fit import HOME, SEEDS
from model import rotate, angle_wrap, features
from pipeline import load, fuse, target_input, baselines, encode
from scene import generate, D

TEST_SEEDS = (5101,5102,5103,5104,5105)
TOL = .15


def save_table(path, columns, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


class Measurements:
    def __init__(self, n):
        self.n=n
        self.data={}
        self.curves=[]
        self.units=[]
        self.pca=[]

    def add(self, ex, cond, model, name, x):
        v=x.detach().double().cpu().numpy()
        assert v.shape==(self.n,) and np.isfinite(v).all()
        key=(ex,cond,model,name)
        self.data.setdefault(key,[]).append(v)

    def curve(self,ex,cond,model,name,x):
        for t,v in enumerate(x.double().mean(0).tolist(),1):
            self.curves.append([self.seed,ex,cond,model,name,t,v])

    def save(self,out,weights,seeds):
        header=["experiment","condition","model","metric"]
        summary,by_seed,paired=[],[],[]
        rng=np.random.default_rng(5801)
        ids=rng.integers(0,self.n,(4000,self.n))
        raw={}
        for key,rows in self.data.items():
            assert len(rows)==len(seeds)
            x=np.array(rows)
            raw["__".join(key)]=x.astype("float32")
            avg=x.mean(1)
            summary.append([*key,avg.mean(),avg.std(ddof=1) if len(avg)>1 else 0])
            by_seed.extend([[s,*key,v] for s,v in zip(seeds,avg)])
        def compare(ex,c,m,other_c,other_m,metric):
            a=np.array(self.data[ex,c,m,metric])
            b=np.array(self.data[ex,other_c,other_m,metric])
            d=(a-b).mean(0)
            lo,hi=np.quantile(d[ids].mean(1),[.025,.975])
            paired.append([ex,c,m,other_c,other_m,metric,d.mean(),lo,hi])
        compare("E1","turn","vision","turn","zero_yaw","visible_error")
        compare("E2","gap10","adaptive","gap10","hold","last_blank")
        for c in ["moved5","static5","outlier5","glitch5"]:
            for b in ["hold","mean5","kalman","matched","plain_02"]:
                compare("E3",c,"adaptive",c,b,"blank_error")
        for b in ["path","uniform","raw"]:
            compare("E4","intact","adaptive","intact",b,"pose_error")
        compare("E4","hide_stable","adaptive","hide_volatile","adaptive","pose_error")
        for pct in [10,30,50]:
            compare("E5","moved","selective%d"%pct,"moved","random%d"%pct,"blank_error")
        save_table(out/"summary.csv",header+["mean","sd_seeds"],summary)
        save_table(out/"by_seed.csv",["seed"]+header+["value"],by_seed)
        save_table(out/"paired.csv",["experiment","condition_a","model_a","condition_b","model_b",
                                    "metric","difference","ci025","ci975"],paired)
        save_table(out/"curves.csv",["seed"]+header+["frame","mean"],self.curves)
        save_table(out/"units.csv",["seed","unit","direction_index","position_r2","update_score",
                   "direction0","direction45","direction90","direction135","direction180",
                   "direction225","direction270","direction315"],self.units)
        save_table(out/"pca.csv",["seed","condition","frame","pc1","pc2","var1","var2"],self.pca)
        np.savez_compressed(out/"trials.npz",**raw)
        meta=dict(test_seeds=TEST_SEEDS,probe_seed=5205,random_lesion_seed=5305,init_seeds=list(seeds),
                  conflict_fov=360, random_glitch_seed=TEST_SEEDS[2]+10000,
                  scenes=self.n,landmarks=8,FOV=120,threshold=TOL,window=8,
                  paired_resamples=4000,resampling_seed=5801,
                  training=json.loads((weights/"training.json").read_text(encoding="utf-8")))
        (out/"protocol.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


def error(x,y):
    return (x-y).norm(dim=-1)


def evaluate_view(nets,r):
    for mode in ("turn","walk"):
        s=generate(r.n,TEST_SEEDS[0],mode)
        body,v=s.obs.body,s.obs.visible
        count=v.sum((1,2)).clamp_min(1)
        oracle=rotate(body,s.yaw[...,None])+s.position[:,:,None]
        poses={"geometry":oracle, "vision":encode(nets["vision"],body,s.position,s.yaw),
               "zero_yaw":encode(nets["vision"],body,s.position,s.yaw*0)}
        for method in ("raw","path","adaptive"):
            poses[method]=fuse(nets,s.obs,method)[0]
        for key,p in poses.items():
            center=(p*v[...,None]).sum(1)/v.sum(1).clamp_min(1)[...,None]
            for name,tgt in [("visible_error",s.world),("spread",center[:,None])]:
                r.add("E1",mode,key,name,(error(p,tgt)*v).sum((1,2))/count)


def evaluate_occlusion(nets,r):
    for gap in [0,5,10,26]:
        s=generate(r.n,TEST_SEEDS[1],condition="freeze",gap=gap)
        f=target_input(nets,s.obs)
        pred=baselines(f)
        pred["legacy48"]=nets["legacy48"](f)
        cond="gap%d"%gap
        for name in ("matched","adaptive"):
            p,_,_,h=nets[name](f)
            pred[name]=p
            r.curve("E2",cond,name,"state_drift",error(h[:,:32],h[:,5:6]))
        for name,p in pred.items():
            d=error(p,s.world[:,:,0])
            r.curve("E2",cond,name,"error",d[:,:32])
            r.add("E2",cond,name,"frame16",d[:,15])
            if gap:
                r.add("E2",cond,name,"last_blank",d[:,5+gap])
                r.add("E2",cond,name,"mean_blank",d[:,6:6+gap].mean(1))
                if gap<26:
                    r.add("E2",cond,name,"reappear1",d[:,6+gap])
                    r.add("E2",cond,name,"reappear5",d[:,10+gap])


def evaluate_update(nets,r):
    settings=[(name,k) for name in ("moved","static") for k in (1,2,3,5,8,12,16,32)]
    settings += [(name,5) for name in ("outlier","first_fake","glitch","late_move")]
    for condition,k in settings:
        s=generate(r.n,TEST_SEEDS[2],condition=condition,count=k)
        f=target_input(nets,s.obs)
        end=10+k
        assert f[:,10:end,2].bool().all() and not f[:,end:,2].bool().any()
        pred=baselines(f)
        pred["legacy48"]=nets["legacy48"](f)
        for name in ("plain_02","plain_10","plain_25","plain_50","matched","adaptive"):
            p,gate,_,_=nets[name](f)
            pred[name]=p
        pred["frozen"]=pred["adaptive"][:,5:6].expand_as(p)
        cond=condition+str(k)
        if k==5:
            r.curve("E3",cond,"adaptive","update_gate",gate[:,:23])
            r.add("E3",cond,"adaptive","last_gate",gate[:,14])
        for name,p in pred.items():
            d=error(p,s.world[:,:,0])
            blank=d[:,end:end+8]
            r.add("E3",cond,name,"blank_error",blank.mean(1))
            r.add("E3",cond,name,"pass_rate",(blank<TOL).all(1))
            r.add("E3",cond,name,"last_visible",d[:,end-1])
            if k==5:
                r.curve("E3",cond,name,"error",d[:,:23])
                if condition=="moved":
                    a=s.world[:,0,0]
                    delta=s.world[:,10,0]-a
                    proj=((p-a[:,None])*delta[:,None]).sum(-1)/delta.square().sum(-1)[:,None]
                    r.curve("E3",cond,name,"progress",proj[:,:23])
                    r.add("E3",cond,name,"retreat",proj[:,14]-proj[:,22])
    # Causal supplement. Can a straight-line move based on the recalled target reach it?
    s=generate(r.n,TEST_SEEDS[2],condition="moved",count=5)
    z,pos,yaw,_=fuse(nets,s.obs)
    f=features(z[:,:,0],s.obs.visible[:,:,0])
    for name in ["matched","adaptive","hold"]:
        p=baselines(f)["hold"] if name=="hold" else nets[name](f)[0]
        cmd=rotate(p[:,22]-pos[:,22],-yaw[:,22])
        landed=s.position[:,22]+rotate(cmd,s.yaw[:,22])
        miss=error(landed,s.world[:,22,0])
        r.add("E3","moved5",name,"one_step_success",miss<TOL)
        r.add("E3","moved5",name,"one_step_miss",miss)


def evaluate_anchors(nets,r):
    settings=[("intact",{}),("hide_stable",dict(hide="stable")),("hide_volatile",dict(hide="volatile"))]
    settings += [("conflict%d"%k,dict(conflict=k,fov=360)) for k in (0,15,30,60,90)]
    settings += [("poor_vision",dict(visual_noise=.12)),("poor_motion",dict(odom_scale=2.5))]
    for cond,params in settings:
        s=generate(r.n,TEST_SEEDS[3],"anchors",**params)
        for key in ("raw","path","uniform","adaptive"):
            _,pos,yaw,conf=fuse(nets,s.obs,key)
            angle=angle_wrap(yaw-s.yaw)/D
            dist=error(pos,s.position)
            r.add("E4",cond,key,"pose_error",dist[:,24:].mean(1))
            r.add("E4",cond,key,"yaw_mae",angle[:,24:].abs().mean(1))
            r.add("E4",cond,key,"yaw_bias",angle[:,24:].mean(1))
            if cond=="intact":
                r.curve("E4",cond,key,"pose_error",dist)
                if key=="adaptive":
                    for label,mask in [("stable",s.stable),("volatile",~s.stable)]:
                        avg=(conf*mask[:,None]).sum(-1)/mask.sum(-1)[:,None]
                        r.curve("E4",cond,key,label+"_confidence",avg)
                        r.add("E4",cond,key,label+"_confidence",avg[:,16:24].mean(1))


def neural_data(nets,n,seed):
    data={}
    for key in ("static","moved"):
        s=generate(n,seed,condition=key,count=5)
        f=target_input(nets,s.obs)
        p,_,_,h=nets["adaptive"](f)
        data[key]=(s,f,h,p)
    return data


def evaluate_repr(nets,r):
    # Discovery data only: tuning, selection, PCA basis and probe fit.
    tr=neural_data(nets,768,5205)
    test=neural_data(nets,r.n,TEST_SEEDS[4])
    base=tr["static"][2][:,5].double()
    loc=tr["static"][0].world[:,0,0].double()
    a=torch.atan2(loc[:,1],loc[:,0])
    bins=torch.floor(((a+math.pi/8)%(2*math.pi))/(math.pi/4)).long()
    tuning=torch.stack([base[bins==i].mean(0) for i in range(8)])
    direction=tuning.std(0)/base.std(0).clamp_min(1e-8)
    centered=base-base.mean(0)
    design=loc-loc.mean(0)
    fitted=design@torch.linalg.lstsq(design,centered).solution
    r2=1-(centered-fitted).square().sum(0)/centered.square().sum(0).clamp_min(1e-10)
    diff=(tr["moved"][2]-tr["static"][2])[:,10:15]
    select=diff.abs().mean((0,1))
    chosen=select.argsort(descending=True)
    for j in range(64):
        r.units.append([r.seed,j,direction[j].item(),r2[j].item(),select[j].item(),*tuning[:,j].tolist()])
    H=torch.cat([v[2][:,:23] for v in tr.values()]).flatten(0,1).double()
    center=H.mean(0)
    _,val,V=torch.linalg.svd(H-center,full_matrices=False)
    ratio=val.square()/val.square().sum()
    def probe_x(h):
        a=h[:,15:23].double()
        return torch.cat((a,torch.ones_like(a[:,:,:1])),2)
    xx=torch.cat([probe_x(v[2]) for v in tr.values()]).flatten(0,1)
    yy=torch.cat([v[0].world[:,15:23,0] for v in tr.values()]).flatten(0,1).double()
    penalty=torch.eye(65,dtype=torch.float64)*.001
    penalty[-1,-1]=0
    beta=torch.linalg.solve(xx.T@xx+penalty,xx.T@yy)
    # One time-resolved trajectory per condition, same held-out scene and projection basis.
    # The memory stores xy separately. Compare those coordinates with the gate network's h.
    for cond,(s,f,h,p) in test.items():
        pcs=(h[0,:23].double()-center)@V[:2].T
        for j,row in enumerate(pcs.tolist(),1):
            r.pca.append([r.seed,cond,j,*row,*ratio[:2].tolist()])
        truth=s.world[:,15:23,0]
        r.add("E5",cond,"intact","blank_error",error(p[:,15:23],truth).mean(1))
        r.add("E5",cond,"probe","blank_error",error(probe_x(h)@beta,truth).mean(1))
        rng=torch.Generator().manual_seed(5305)
        for pct in (10,30,50):
            size=round(64*pct/100)
            masks=torch.ones(9,64)
            masks[0,chosen[:size]]=0
            for mask in masks[1:]:
                mask[torch.randperm(64,generator=rng)[:size]]=0
            # Clamp states from t=1 onwards. A mask of 1 leaves recurrence unchanged.
            x=f[:,:23].repeat(9,1,1)
            lesion=masks.repeat_interleave(r.n,0)
            lesioned=nets["adaptive"](x,lesion)[0].view(9,r.n,23,2)
            d=error(lesioned[:,:,15:23],truth[None]).mean(-1)
            r.add("E5",cond,"selective%d"%pct,"blank_error",d[0])
            r.add("E5",cond,"random%d"%pct,"blank_error",d[1:].mean(0))


@torch.inference_mode()
def run(root,out,n=512,seeds=SEEDS):
    torch.set_num_threads(4)
    out.mkdir(exist_ok=True,parents=True)
    r=Measurements(n)
    for seed in seeds:
        r.seed=seed
        nets=load(root,seed)
        # Compare just the original 48-unit memory on the exact same corrected measurements.
        legacy = torch.load(HOME.parent/"results_fov5"/("seed_%d"%seed)/"models.pt",
                            map_location="cpu", weights_only=True)["memory"]
        recurrent = torch.nn.GRU(3,48,batch_first=True)
        linear = torch.nn.Linear(48,2)
        recurrent.load_state_dict({k[4:]:v for k,v in legacy.items() if k.startswith("gru.")})
        linear.load_state_dict({k[8:]:v for k,v in legacy.items() if k.startswith("readout.")})
        nets["legacy48"]=lambda x: linear(recurrent(x[..., :3])[0])
        for task in (evaluate_view,evaluate_occlusion,evaluate_update,evaluate_anchors,evaluate_repr):
            task(nets,r)
            print("Completed",seed,task.__name__,flush=True)
    r.save(out,root,seeds)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=HOME)
    parser.add_argument("--out",type=Path,default=HOME/"replay")
    parser.add_argument("--n",type=int, default=512)
    parser.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    args=parser.parse_args()
    if args.n<1 or len(set(args.seeds))!=len(args.seeds) or not set(args.seeds).issubset(SEEDS):
        parser.error("Use a positive scene count and unique seeds from 7, 19, 43 for legacy comparisons.")
    if (args.out/"summary.csv").exists():
        parser.error("Use a new --out directory. No scores were overwritten.")
    run(args.weights,args.out,args.n,args.seeds)
