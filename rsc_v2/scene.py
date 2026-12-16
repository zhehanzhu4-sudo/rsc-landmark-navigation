"""Paired 2-D scenes. The inference interface is Sensors, never the scoring object."""
from dataclasses import dataclass
import math
import torch

from model import rotate
from motion import integrate

L = 8
D = math.pi/180


@dataclass
class Sensors:
    body: torch.Tensor
    visible: torch.Tensor
    odom: torch.Tensor
    start: torch.Tensor


@dataclass
class Scene:
    obs: Sensors
    world: torch.Tensor
    position: torch.Tensor
    yaw: torch.Tensor
    stable: torch.Tensor
    alternate: torch.Tensor


def generate(n, seed, mode="memory", condition="static", gap=0, count=5,
             conflict=0, hide="", visual_noise=.04, odom_scale=1., fov=120):
    """Mode turn/walk for E1, memory for E2/E3/E5, anchors for E4.
    Frame numbers in the code are zero-based. The target channel 0 is never identified to the model.
    """
    if mode not in ("turn","walk","memory","anchors") or condition not in (
            "static","moved","late_move","outlier","first_fake","glitch","freeze"):
        raise ValueError("Invalid scene")
    if not (1 <= count <= 32 and 0 <= gap <= 26 and 0 < fov <= 360):
        raise ValueError("Invalid duration or field of view")
    g = torch.Generator().manual_seed(seed)
    def u(*shape):
        return torch.rand(*shape, generator=g)
    T = 50 if mode=="memory" else 48
    t = torch.arange(T)[None]
    start = (2*u(n)-1)*math.pi
    phase = u(n,1)*math.pi*2
    sign = torch.where(u(n,1)>.5, 1., -1.)
    if mode in ("turn","walk"):
        turn = sign.expand(-1,T)*2*math.pi/T
        moving = float(mode=="walk")
        act = torch.stack((moving*.033*torch.cos(.23*t+phase),
                           moving*.022*torch.sin(.31*t+phase), turn), -1)
    else:
        # The target remains in view except for explicit interventions.
        path = torch.stack((.046*torch.sin(t*.23+phase), .035*torch.cos(t*.33+phase)), -1)
        yaw_rel = .065*torch.sin(.24*t+phase)
        path = path-path[:, :1]
        yaw_rel = yaw_rel-yaw_rel[:, :1]
        act = torch.zeros(n,T,3)
        act[:,1:,:2] = rotate(path.diff(dim=1), -yaw_rel[:,:-1])
        act[:,1:,2] = yaw_rel.diff(dim=1)
    act[:,0] = 0
    pos, yaw = integrate(act,start)
    odom = act + odom_scale*torch.randn(n,T,3,generator=g)*torch.tensor([.009,.009,1.4*D])
    odom[:,0] = 0.
    spread = math.pi if mode in ("turn","walk") else .62
    ang = start[:,None]+spread*(u(n,L)*2-1)
    radius = .85+1.12*u(n,L)
    near = .83+.29*u(n,L)
    far = near+.64+.31*u(n,L)
    swap = u(n,L) < .5
    if mode=="memory":
        radius[:,0] = torch.where(swap, near, far)[:,0]
        ang[:,0] = start+.35*(2*u(n)-1)
    if mode=="anchors":
        radius = torch.where(swap, near, far)
    def polar(r,a):
        return torch.stack((r*a.cos(), r*a.sin()),-1)
    layout = polar(radius,ang)
    other = polar(torch.where(swap,far,near),ang+.23*(2*u(n,L)-1))
    if mode=="anchors":
        other = polar(torch.where(swap,far,near),start[:,None]+.62*(2*u(n,L)-1))
    world = layout[:,None].expand(-1,T,-1,-1).clone()
    blocked = torch.zeros(n,T,L,dtype=torch.bool)
    stable = torch.ones(n,L,dtype=torch.bool)
    if mode=="memory":
        if condition == "freeze":
            blocked[:,6:6+gap,0] = True
        else:
            blocked[:,6:,0] = True
            blocked[:,10:10+count,0] = False
            if condition=="moved":
                world[:,10:,0]=other[:,None,0]
                stable[:,0]=False
            elif condition=="late_move":
                # At the last visible frame the displacement is real but indistinguishable
                # from outlier. Future blank inputs cannot resolve this ambiguity.
                world[:,9+count:,0]=other[:,None,0]
                stable[:,0]=False
    if mode=="anchors":
        # Shuffle reliability classes within each scene. Four landmarks relocate repeatedly.
        stable = u(n,L).argsort(1) < L//2
        for k in range(8,T,8):
            moved = other if k==8 else polar(.85+1.12*u(n,L),start[:,None]+.62*(2*u(n,L)-1))
            world[:,k:k+8] = torch.where(stable[:,None,:,None],layout[:,None],moved[:,None])
        if hide:
            if hide not in ("stable","volatile"):
                raise ValueError("Unknown removal")
            blocked[:,24:] = (stable if hide=="stable" else ~stable)[:,None]
    body = rotate(world-pos[:,:,None],-yaw[:,:,None])
    # Glitches affect the sensor, never the scored world coordinates.
    if condition in ("outlier","first_fake","glitch"):
        if condition=="glitch":
            # A separate generator preserves identical per-frame sensor noise across conditions.
            j = torch.randint(10,10+count,(n,),generator=torch.Generator().manual_seed(seed+10000))
        else:
            j = torch.full((n,),10+count-1 if condition=="outlier" else 10)
        row = torch.arange(n)
        body[row,j,0] = rotate(other[:,0]-pos[row,j], -yaw[row,j])
    if conflict:
        # Rotate the visual panorama to indicate a larger yaw without changing the physical pose.
        body[:,24:] = rotate(body[:,24:], torch.tensor(-conflict*D))
    bearing = torch.atan2(body[...,1],body[...,0])
    vis = (bearing.abs() <= .5*fov*D) & ~blocked
    jitter = visual_noise*torch.randn(n,T,L,2,generator=g)
    measure = (body+jitter)*vis[...,None]
    return Scene(Sensors(measure,vis,odom,start), world,pos,yaw,stable,other)
