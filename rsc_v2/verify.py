"""Independent numerical consistency, pairing, causality, and statistics checks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from fit import HOME, RATES
from scene import generate, Sensors
from model import features, tracks
from pipeline import load, map_state, target_input, baselines


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_data():
    for ratio in RATES:
        x,y,_,change,_=tracks(1000, 4102,ratio)
        assert int(change.sum())==round(y.shape[0]*y.shape[1]*ratio)
        assert (x[...,:2][~x[...,2].bool()]==0).all()
    a,b,c,d,g=[generate(40,5401,condition=k) for k in
               ("moved","static","outlier","late_move","glitch")]
    assert a.world.shape==(40,50,8,2)
    assert torch.equal(a.obs.body[:,:10],b.obs.body[:,:10])
    assert torch.equal(c.obs.body,d.obs.body) and not torch.equal(c.world,d.world)
    assert torch.equal(c.obs.body[:,14],a.obs.body[:,14])
    assert torch.equal(b.world,c.world)
    assert torch.equal(b.obs.odom,g.obs.odom)
    assert ((g.obs.body!=b.obs.body).any(-1).sum((1,2))==1).all()
    assert torch.equal(a.obs.body[:,:,1:],b.obs.body[:,:,1:])
    for s in [a,b,c,d,g]:
        assert (s.obs.body[~s.obs.visible]==0).all()
    e=generate(40,5402,"anchors",hide="stable")
    f=generate(40,5402,"anchors",hide="volatile")
    assert torch.equal(e.obs.body[:,:24],f.obs.body[:,:24])
    assert torch.equal(e.world,f.world)
    assert (e.obs.visible[:,24:].sum(-1)==4).all()
    assert (f.obs.visible[:,24:].sum(-1)==4).all()


def check_inference(nets):
    scene=generate(24,5403,condition="moved")
    o=scene.obs
    pred=map_state(nets,o)
    # Prefix evaluation must agree with full replay, including within the blank.
    for t in [1,6,10,11,15,19]:
        prefix=Sensors(o.body[:,:t],o.visible[:,:t],o.odom[:,:t],o.start)
        for actual,partial in zip(pred,map_state(nets,prefix)):
            torch.testing.assert_close(actual[:,:t],partial,atol=3e-5,rtol=1e-4)
    x=target_input(nets,o)
    p,k,_,_=nets["adaptive"](x)
    torch.testing.assert_close(p,pred[0][:,:,0],rtol=1e-4,atol=3e-6)
    assert not k[:,15:].any()
    torch.testing.assert_close(p[:,15:23],p[:,14:15].expand(-1,8,-1))
    # Repeated forward passes and recurrent intervention with no disabled units agree.
    no_lesion=nets["adaptive"](x,torch.ones(1,64))[0]
    torch.testing.assert_close(no_lesion,p,atol=1e-5,rtol=1e-5)
    rules=baselines(x)
    torch.testing.assert_close(rules["mean5"][:,22],x[:,10:15,:2].mean(1))
    torch.testing.assert_close(rules["hold"][:,22],x[:,14,:2])
    perm=torch.tensor([4,1,6,7,2,3,5,0])
    swapped=Sensors(o.body[:,:,perm],o.visible[:,:,perm],o.odom,o.start)
    pred2=map_state(nets,swapped)
    torch.testing.assert_close(pred[0][:,:,perm],pred2[0],atol=3e-5,rtol=1e-4)


def check_results(root):
    meta=json.loads((root/"protocol.json").read_text(encoding="utf-8"))
    keys=("experiment","condition","model","metric")
    summary=table(root/"summary.csv")
    seed_table=table(root/"by_seed.csv")
    n,seeds=meta["scenes"],meta["init_seeds"]
    individual={tuple(row[c] for c in keys)+(int(row["seed"]),):float(row["value"]) for row in seed_table}
    assert {row["experiment"] for row in summary}=={"E1","E2","E3","E4","E5"}
    assert len(individual)==len(summary)*len(seeds)==len(seed_table)
    with np.load(root/"trials.npz",allow_pickle=False) as archive:
        assert len(archive.files)==len(summary)
        all_data={k:archive[k].astype(float) for k in archive.files}
    for row in summary:
        k=tuple(row[c] for c in keys)
        data=all_data["__".join(k)]
        assert data.shape==(len(seeds),n) and np.isfinite(data).all()
        avg=data.mean(1)
        np.testing.assert_allclose(avg,[individual[k+(s,)] for s in seeds],atol=2e-6)
        np.testing.assert_allclose(avg.mean(),float(row["mean"]),atol=2e-6)
        if len(seeds)>1:
            np.testing.assert_allclose(avg.std(ddof=1),float(row["sd_seeds"]),atol=2e-6)
        if k[-1]=="pass_rate":
            assert np.isin(data,[0,1]).all()
    ids=np.random.default_rng(meta["resampling_seed"]).integers(0,n,(meta["paired_resamples"],n))
    for row in table(root/"paired.csv"):
        def values(side):
            key="__".join((row["experiment"],row["condition_"+side],row["model_"+side],row["metric"]))
            return all_data[key].mean(0)
        delta=values("a")-values("b")
        ci=np.quantile(delta[ids].mean(1),[.025,.975])
        np.testing.assert_allclose([delta.mean(),*ci],
            [float(row[c]) for c in ["difference","ci025","ci975"]],atol=2e-6)
    assert len(table(root/"units.csv"))==64*len(seeds)
    assert len(table(root/"pca.csv"))==23*2*len(seeds)
    print("Verified %d metrics, %d seeds, %d paired scenes per condition."%(len(summary),len(seeds),n))
    return meta,all_data


@torch.inference_mode()
def verify(root,weights):
    torch.set_num_threads(3)
    check_data()
    meta,data=check_results(root)
    # Independent 23-frame pass with original 8-channel tensor, not only the target channel.
    s=generate(meta["scenes"],meta["test_seeds"][2],condition="moved")
    o=s.obs
    inp=Sensors(o.body[:,:23],o.visible[:,:23],o.odom[:,:23],o.start)
    for i,seed in enumerate(meta["init_seeds"]):
        nets=load(weights,seed)
        check_inference(nets)
        pred=map_state(nets,inp)[0]
        d=(pred[:,15:23,0]-s.world[:,15:23,0]).norm(dim=-1)
        np.testing.assert_allclose(d.mean(1).numpy(),data["E3__moved5__adaptive__blank_error"][i],atol=5e-6)
        np.testing.assert_array_equal((d<meta["threshold"]).all(1).numpy(),
                                      data["E3__moved5__adaptive__pass_rate"][i])
    print("Passed pairing, mask, intervention, causality, channel symmetry and full map replay.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HOME)
    p.add_argument("--weights",type=Path,default=HOME)
    args=p.parse_args()
    verify(args.out,args.weights)
