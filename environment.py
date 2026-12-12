"""Five identifiable landmarks in a planar moving observer's horizontal field of view."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

TRAIN_SEED, VALID_SEED, TEST_SEED = 101, 202, 303
LANDMARKS, LENGTH, DEFAULT_FOV, NOISE = 5, 32, 120.0, 0.04
RESULTS = Path("results_fov5")


def fov_angle(value):
    deg = float(value)
    if not 1 <= deg <= 360:
        raise ValueError("Horizontal FOV must be between 1 and 360 degrees.")
    return deg


def rotate(xy, angle):
    """Counterclockwise rotation. angle broadcasts over all leading axes."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c*xy[..., 0]-s*xy[..., 1], s*xy[..., 0]+c*xy[..., 1]), axis=-1)


def step_pose(position, heading, action):
    """Translate in the old body frame, then turn; inputs can be batched."""
    return position + rotate(action[..., :2], heading), heading + action[..., 2]


def observe(world, position, heading, fov, blocked=False, jitter=0.0):
    """Noise affects measurements only after geometric visibility is determined."""
    body = rotate(world-position[..., None, :], -np.asarray(heading)[..., None])
    bearing = np.arctan2(body[..., 1], body[..., 0])
    in_view = (np.abs(bearing) <= np.deg2rad(fov_angle(fov)/2)+1e-12)
    in_view &= np.linalg.norm(body, axis=-1) > 1e-9
    visible = in_view & ~np.asarray(blocked, dtype=bool)
    return np.where(visible[..., None], body+jitter, 0), in_view, visible


@dataclass
class Episodes:
    x: np.ndarray          # [trial, frame, landmark, (u,v,cos,sin,visible,px,py)]
    world: np.ndarray      # [trial,frame,landmark,2], label only
    theta: np.ndarray
    usable: np.ndarray     # seen at least once since latest actual position change
    position: np.ndarray
    actions: np.ndarray    # [forward,left,turn], zero at frame 1
    in_view: np.ndarray
    blocked: np.ndarray
    target_id: np.ndarray

    def target(self, array):
        """Select the randomized experimental landmark per trial, preserving time."""
        return array[np.arange(len(array)), :, self.target_id]


def trajectories(rng, start, mode, fov, guided, length=LENGTH):
    n = len(start)
    t = np.arange(length)[None, :]
    phase = rng.uniform(-np.pi, np.pi, (n,1))
    sign = rng.choice([-1.,1.], (n,1))
    turn = sign * (0.15 + rng.uniform(0,.11,(n,1))) + .04*np.sin(t*.5+phase)
    forward = .045*np.cos(t*.22+phase)
    left = .032*np.sin(t*.31+phase)
    if mode in ("rotation","walk"):
        turn = np.broadcast_to(sign*2*np.pi/length, (n,length)).copy()
    if mode == "rotation":
        forward.fill(0)
        left.fill(0)
    action = np.stack((forward,left,turn), axis=-1)
    # Controlled occlusion/update trials follow a short 2D path looking toward A/B.
    # Keeping A and B in the physical cone makes the evidence count exact.
    scale = min(1., np.deg2rad(fov/2))
    rel_xy = np.stack((.12*(np.sin(t*.22+phase)-np.sin(phase)),
                       .07*scale*(np.cos(t*.26+phase)-np.cos(phase))), axis=-1)
    yaw = .18*scale*(np.sin(t*.27+phase)-np.sin(phase))
    guided_steps = rotate(np.diff(rel_xy,axis=1), -yaw[:,:-1])
    action[guided,1:,:2] = guided_steps[guided]
    action[guided,1:,2] = np.diff(yaw,axis=1)[guided]
    action[:,0] = 0
    pose = np.zeros((n,length,2))
    theta = np.empty((n,length))
    theta[:,0] = start
    for j in range(1,length):
        pose[:,j],theta[:,j] = step_pose(pose[:,j-1],theta[:,j-1],action[:,j])
    return pose,theta,action


def scenario(n, seed, mode="mixed", gap=10, evidence=3, moved=True, noise=NOISE,
             fov=DEFAULT_FOV, length=LENGTH):
    fov = fov_angle(fov)
    if n < 1 or noise < 0:
        raise ValueError("Need at least one trial and nonnegative observation noise.")
    if length < LENGTH:
        raise ValueError('Use at least the original 32 frames.')
    rng = np.random.default_rng(seed)
    row = np.arange(n)
    target = rng.integers(0,LANDMARKS,n)
    start = rng.uniform(-np.pi,np.pi,n)
    angle = rng.uniform(-np.pi,np.pi,(n,LANDMARKS))
    radius = np.sqrt(rng.uniform(.5**2,1.85**2,(n,LANDMARKS)))
    layout = np.stack((radius*np.cos(angle),radius*np.sin(angle)),axis=-1)
    # A near/far order is randomly swapped so a fixed radial update cannot solve the task.
    near = rng.uniform(.8,1.1,n)
    far = near+rng.uniform(.7,1.0,n)
    swap = rng.random(n)<.5
    ra, rb = np.where(swap,far,near), np.where(swap,near,far)
    offset = rng.uniform(-.10,.10,n)*min(1.,np.deg2rad(fov/2))
    direction = np.stack((np.cos(start),np.sin(start)),axis=-1)
    layout[row,target] = ra[:,None]*direction
    after = rb[:,None]*rotate(direction,offset)
    guided = np.full(n, mode in ("visible","gap","lasting","update"))
    if mode == "mixed":
        guided = rng.random(n)<.5
    pos,theta,actions = trajectories(rng,start,mode,fov,guided,length)
    world = np.broadcast_to(layout[:,None],(n,length,LANDMARKS,2)).copy()
    t = np.arange(length)[None,:]
    blocked = np.zeros((n,length,LANDMARKS),bool)
    switch = np.zeros((n,length),bool)
    if mode == "mixed":
        onset = rng.integers(4,10,(n,1))
        reveal = onset+rng.integers(3,12,(n,1))
        end = reveal+rng.integers(1,7,(n,1))
        kind = rng.integers(0,5,(n,1))
        blocked[row,:,target] = (((kind>0)&(t>=onset)&(t<reveal)) |
                                 ((kind==2)&(t>=onset)) | ((kind>=3)&(t>=end)))
        switch = (kind==3)&(t>=onset)
        # Independent short interruptions for the four other landmark channels.
        begin = rng.integers(4,24,(n,1,LANDMARKS))
        duration = rng.integers(0,7,(n,1,LANDMARKS))
        extra = (t[...,None]>=begin) & (t[...,None]<begin+duration)
        extra[row,:,target] = False
        blocked |= extra
    elif mode in ("gap","lasting"):
        if mode=="gap" and not 1 <= gap <= length-7:
            raise ValueError("Gap must leave a reappearance frame.")
        blocked[row,6:6+gap if mode=="gap" else length,target] = True
    elif mode == "update":
        if not 1 <= evidence <= length-11:
            raise ValueError("Evidence must leave a second blank.")
        blocked[row,6:,target] = True
        blocked[row,10:10+evidence,target] = False
        switch[:,6:] = moved
    elif mode not in ("rotation","walk","visible"):
        raise ValueError("Unknown scenario "+mode)
    world[row,:,target] = np.where(switch[...,None],after[:,None],world[row,:,target])
    # Preserve the original noise for all trials when extending the horizon.
    jitter = rng.normal(0,noise,(n,LENGTH,LANDMARKS,2))
    if length > LENGTH:
        extra_noise = rng.normal(0,noise,(n,length-LENGTH,LANDMARKS,2))
        jitter = np.concatenate((jitter,extra_noise),axis=1)
    body,cone,visible = observe(world,pos,theta,fov,blocked,jitter)
    features = np.broadcast_to(np.stack((np.cos(theta),np.sin(theta)),axis=-1)[:,:,None,:],world.shape)
    positions = np.broadcast_to(pos[:,:,None,:],world.shape)
    x = np.concatenate((body,features,visible[...,None],positions),axis=-1)
    usable = np.maximum.accumulate(visible,axis=1)
    seen_after_move = np.maximum.accumulate(visible[row,:,target] & switch,axis=1)
    usable[row,:,target] &= ~switch | seen_after_move
    return Episodes(x.astype("float32"),world.astype("float32"),theta,usable,pos,actions,
                    cone,blocked,target)


def verify_geometry():
    landmarks = np.array([[1.,0.],[-1.,0.],[.5,np.sqrt(.75)],[0.,1.],[0.,0.]])
    obs,cone,vis = observe(landmarks,np.zeros(2),0.,120.)
    np.testing.assert_array_equal(vis,[True,False,True,False,False])
    assert np.all(obs[~vis]==0)
    _,_,turned = observe(landmarks,np.zeros(2),np.pi,120.)
    assert turned[1] and not turned[0]
    _,_,passed = observe(landmarks,np.array([1.2,0.]),0.,120.)
    assert not passed[0]
    p,heading = step_pose(np.zeros(2),np.pi/2,np.array([1.,.5,-.2]))
    np.testing.assert_allclose(p,[-.5,1.],atol=1e-8)
    np.testing.assert_allclose(heading,np.pi/2-.2)
    for fov in (1.,90.,120.,180.,360.):
        move = scenario(31,18,"update",fov=fov,noise=0)
        sham = scenario(31,18,"update",fov=fov,moved=False,noise=0)
        assert move.world.shape==(31,32,5,2)
        v = move.x[...,4].astype(bool)
        np.testing.assert_array_equal(v,move.in_view & ~move.blocked)
        assert move.target(v)[:,10:13].all() and not move.target(v)[:,13:].any()
        assert np.all(move.x[...,:2][~v]==0)
        assert not move.target(move.usable)[:,6:10].any()
        np.testing.assert_array_equal(move.x[:,:10],sham.x[:,:10])
        other = np.arange(LANDMARKS)[None,:] != move.target_id[:,None]
        np.testing.assert_array_equal(move.x.transpose(0,2,1,3)[other],sham.x.transpose(0,2,1,3)[other])
        recovered = rotate(move.x[...,:2],move.theta[...,None])+move.position[:,:,None,:]
        np.testing.assert_allclose(recovered[v],move.world[v],atol=3e-7)
    free = scenario(12,21,"walk")
    assert (np.ptp(free.position,axis=1)>.05).any()
    assert np.all(~free.usable | np.maximum.accumulate(free.x[...,4].astype(bool), axis=1))


if __name__=="__main__":
    verify_geometry()
    print("Passed five-landmark FOV, translation, masking and paired-trial checks.")
