"""Render five landmarks from the world and the moving observer, or steer with the keyboard."""
import argparse
import csv
from pathlib import Path
import numpy as np
from environment import DEFAULT_FOV, LANDMARKS, RESULTS, fov_angle, observe, scenario, step_pose

COLORS = ["#ce4a37","#2277aa","#99558d","#e79a24","#007f65"]
KEYS = {"w":(.12,0,0), "s":(-.12,0,0), "a":(0,.12,0), "d":(0,-.12,0),
        "left":(0,0,np.deg2rad(12)), "right":(0,0,-np.deg2rad(12))}


def draw(ax, body_ax, landmarks, pos, theta, fov, path, obs, visible):
    from matplotlib.patches import Wedge
    ax.clear()
    body_ax.clear()
    radius = max(1.,np.linalg.norm(landmarks-pos,axis=-1).max()+.15)
    center = np.rad2deg(theta)
    ax.add_patch(Wedge(pos,radius,center-fov/2,center+fov/2,color="#d9eee6",zorder=0))
    ax.plot(path[:,0],path[:,1],color="#536a78",lw=1.3)
    ax.quiver(*pos,np.cos(theta)*.32,np.sin(theta)*.32,angles="xy",scale_units="xy",scale=1,
              color="#172f3d",width=.013,zorder=3)
    body_ax.add_patch(Wedge((0,0),radius,-fov/2,fov/2,color="#d9eee6",zorder=0))
    for j in range(LANDMARKS):
        x,y=landmarks[j]
        face = COLORS[j] if visible[j] else "white"
        ax.scatter(x,y,s=48,facecolors=face,edgecolors=COLORS[j],lw=1.6)
        ax.annotate(str(j+1),(x,y),xytext=(4,4),textcoords="offset points")
        if visible[j]:
            body_ax.scatter(*obs[j],s=48,color=COLORS[j])
            body_ax.annotate(str(j+1),obs[j],xytext=(4,4),textcoords="offset points")
    for axis in (ax,body_ax):
        axis.set_aspect("equal",adjustable="box")
        axis.grid(alpha=.16)
    lo = np.minimum(landmarks.min(0),path.min(0))-.45
    hi = np.maximum(landmarks.max(0),path.max(0))+.45
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel="World x",ylabel="World y")
    body_ax.scatter(0,0,marker=">",s=40,color="#172f3d")
    body_ax.set(xlim=(-radius,radius),ylim=(-radius,radius),xlabel="Forward",ylabel="Left")


def interactive(fov):
    import matplotlib.pyplot as plt
    ex = scenario(1,58,"walk",fov=fov,noise=0)
    landmarks = ex.world[0,0]
    pos,theta = np.zeros(2),float(ex.theta[0,0])
    path=[pos.copy()]
    fig,(world_ax,body_ax) = plt.subplots(1,2,figsize=(10,5),constrained_layout=True)
    def render():
        obs,_,vis = observe(landmarks,pos,theta,fov)
        draw(world_ax,body_ax,landmarks,pos,theta,fov,np.array(path),obs,vis)
        world_ax.set_title("World map | open circle = hidden")
        body_ax.set_title("Observer | {} of 5 visible".format(vis.sum()))
        fig.suptitle("W/S forward/back   A/D left/right   arrow keys turn   R reset   Esc close")
        fig.canvas.draw_idle()
    def on_key(event):
        nonlocal pos,theta,path
        if event.key == "escape":
            plt.close(fig)
            return
        if event.key == "r":
            pos,theta = np.zeros(2),float(ex.theta[0,0])
            path=[pos.copy()]
        elif event.key in KEYS:
            pos,theta = step_pose(pos,theta,np.array(KEYS[event.key]))
            path.append(pos.copy())
        else:
            return
        render()
    # Disable Matplotlib's default shortcuts for save/back/pan on the movement keys.
    import matplotlib as mpl
    for name in mpl.rcParams:
        if name.startswith("keymap."):
            mpl.rcParams[name] = [key for key in mpl.rcParams[name] if key not in set(KEYS)|{"r","escape"}]
    fig.canvas.mpl_connect("key_press_event",on_key)
    render()
    plt.show()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RESULTS)
    p.add_argument("--fov",type=fov_angle,default=DEFAULT_FOV)
    p.add_argument("--interactive",action="store_true")
    p.add_argument("--mode",choices=["walk","rotation","update","gap","lasting"],default="walk")
    args=p.parse_args()
    if args.interactive:
        interactive(args.fov)
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    args.out.mkdir(parents=True,exist_ok=True)
    ex=scenario(1,58,args.mode,fov=args.fov,noise=0)
    with (args.out/"example_sequence.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["frame","landmark","target","observer_x","observer_y","theta_rad",
                         "forward_step","left_step","turn_rad","world_x","world_y","in_fov",
                         "blocked","visible","measured_forward","measured_left","scoreable"])
        for t in range(ex.x.shape[1]):
            for j in range(LANDMARKS):
                writer.writerow([t+1,j+1,int(j==ex.target_id[0]),*ex.position[0,t],ex.theta[0,t],
                                 *ex.actions[0,t],*ex.world[0,t,j],int(ex.in_view[0,t,j]),
                                 int(ex.blocked[0,t,j]),int(ex.x[0,t,j,4]),*ex.x[0,t,j,:2],
                                 int(ex.usable[0,t,j])])
    fig,axs=plt.subplots(2,3,figsize=(10.3,6.1),constrained_layout=True)
    for col,t in enumerate([0,8,16]):
        draw(axs[0,col],axs[1,col],ex.world[0,t],ex.position[0,t],ex.theta[0,t],args.fov,
             ex.position[0,:t+1],ex.x[0,t,:,:2],ex.x[0,t,:,4].astype(bool))
        axs[0,col].set_title("Frame {} | {} visible".format(t+1,int(ex.x[0,t,:,4].sum())))
    fig.suptitle("World map (top) and sensed landmarks (bottom) | FOV {:g} degrees".format(args.fov))
    fig.savefig(args.out/"demo.png",dpi=170)
    plt.close(fig)
    print("Wrote demo.png and example_sequence.csv in",args.out)


if __name__ == "__main__":
    main()
