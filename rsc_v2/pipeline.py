"""Online estimates evaluated in parallel over time wherever possible."""
import torch
from model import MapMemory, Vision, features, rotate, angle_wrap
from motion import Motion, integrate


def load(root, seed, device="cpu"):
    weights = torch.load(root/("v2_%d.pt"%seed), map_location="cpu", weights_only=True)
    models = {}
    for name, state in weights.items():
        net = Vision() if name=="vision" else MapMemory(name=="adaptive")
        net.load_state_dict(state)
        models[name] = net.to(device).eval()
    net = Motion()
    net.load_state_dict(torch.load(root/("motion_%d.pt"%seed),map_location="cpu",weights_only=True))
    models["motion"] = net.to(device).eval()
    return models


def encode(net, body, pos, yaw):
    return net(body, yaw[...,None].expand_as(body[...,0]))+pos[:,:,None]


def pack(z, vis):
    n,t,l,_=z.shape
    return features(z.transpose(1,2).reshape(n*l,t,2),vis.transpose(1,2).reshape(n*l,t))


def initial_anchors(raw, vis):
    # Prefixes only. Keep the average of the first three sightings as the reference map.
    first = vis & (vis.long().cumsum(1)<=3)
    count = first.long().cumsum(1)
    refs = (raw*first[...,None]).cumsum(1)/count[...,None].clamp_min(1)
    return refs, count


def register(body, reference, weight, pos, yaw):
    """Weighted 2-D rigid fit. Fewer than two anchors -> odometry only."""
    w = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
    b = (body*w[...,None]).sum(-2)
    r = (reference*w[...,None]).sum(-2)
    x, y = body-b[...,None,:], reference-r[...,None,:]
    dot = (w*(x*y).sum(-1)).sum(-1)
    det = (w*(x[...,0]*y[...,1]-x[...,1]*y[...,0])).sum(-1)
    theta = torch.atan2(det, dot)
    center = r-rotate(b, theta)
    valid = ((weight>.01).sum(-1)>=2) & (dot.square()+det.square() > .001)
    # Blend with independent path integration. An invalid registration supplies no correction.
    a = .78*valid.float()
    return torch.lerp(pos, center, a[...,None]), yaw+a*angle_wrap(theta-yaw)


def fuse(nets, obs, method="adaptive"):
    """No target coordinates, stability labels, noise level or condition names enter this module."""
    vis, body = obs.visible, obs.body
    n,t,l=vis.shape
    u = obs.odom if method=="raw" else nets["motion"](obs.odom)
    pos, yaw = integrate(u, obs.start)
    raw = encode(nets["vision"],body,pos,yaw)
    conf = torch.ones_like(vis,dtype=body.dtype)
    if method not in ("raw","path"):
        if method not in ("uniform","adaptive"):
            raise ValueError(method)
        refs, count = initial_anchors(raw,vis)
        if method=="adaptive":
            inp = pack(raw, vis)
            net = nets["adaptive"]
            logits = net.head(net.gru(inp)[0])[...,1]
            conf = logits.sigmoid().reshape(n,l,t).transpose(1,2)
        # Exclude the current frame from reference building. The current residual can change trust.
        weight = conf.square()*vis*(count.roll(1,1)>=3)
        weight[:,0] = 0
        pos,yaw = register(body,refs.roll(1,1),weight,pos,yaw)
    z = encode(nets["vision"],body,pos,yaw)*vis[...,None]
    return z,pos,yaw,conf


def map_state(nets, obs):
    """Full multi-landmark output [scene, time, landmark, xy] and corrected observer pose."""
    z,pos,yaw,conf=fuse(nets,obs)
    n,t,l=obs.visible.shape
    pred,gate,_,_=nets["adaptive"](pack(z,obs.visible))
    return (pred.reshape(n,l,t,2).transpose(1,2), pos, yaw, conf,
            gate.reshape(n,l,t).transpose(1,2))


def baselines(f):
    z, vis = f[...,:2],f[...,2].bool()
    n,t = vis.shape
    seen = vis.long().cumsum(1)
    row = torch.arange(n,device=z.device)
    # Last five actual observations, irrespective of intervening occlusions.
    history = z.new_zeros(n,t+1,2)
    rr,tt=torch.where(vis)
    history[rr,seen[rr,tt]]=z[rr,tt]
    last=history[row[:,None],seen]
    sums=history.cumsum(1)
    window=(sums[row[:,None],seen]-sums[row[:,None],(seen-5).clamp_min(0)])
    mean5=window/seen.clamp(1,5)[...,None]
    # Scalar random-walk Kalman filter shared by x and y. Same noise settings in all conditions.
    mu=z.new_zeros(n,2)
    var=z.new_full((n,),1.)
    seq=[]
    for obs, attend in zip(z.unbind(1),vis.unbind(1)):
        var = var+.012**2
        k=(var/(var+.04**2))*attend
        mu=torch.lerp(mu,obs,k[:,None])
        var=var*(1-k)
        seq.append(mu)
    return dict(frame=z,hold=last,mean5=mean5,kalman=torch.stack(seq,1))


def target_input(nets,obs,method="adaptive"):
    z,_,_,_=fuse(nets,obs,method)
    return features(z[:,:,0],obs.visible[:,:,0])
