"""Regenerate the five report figures from saved measurements."""
import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
import numpy as np

from verify import table, HOME

teal,blue,gold,slate,red="#05786C","#266597","#BE7322","#65778C","#BF4A3F"
ink="#182F41"
def draw(root):
    available={f.name for f in font_manager.fontManager.ttflist}
    font=next((n for n in ["Microsoft YaHei","Noto Sans CJK SC","DengXian","PingFang SC","Noto Sans SC","SimHei"] if n in available),None)
    if not font:
        print("Install a CJK font to render the Chinese labels. Numerical results are unchanged.")
        return
    plt.rcParams.update({"font.family":font,"font.size":10,"axes.unicode_minus":False,
        "text.color":ink,"axes.labelcolor":ink,"xtick.color":"#415869","ytick.color":"#415869",
        "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
        "axes.edgecolor":"#BCCED3","axes.titleweight":"bold","axes.titlepad":13})
    summary={(r["experiment"],r["condition"],r["model"],r["metric"]):float(r["mean"])
             for r in table(root/"summary.csv")}
    curves=defaultdict(list)
    for row in table(root/"curves.csv"):
        key=tuple(row[k] for k in ["experiment","condition","model","metric","frame"])
        curves[key].append(float(row["mean"]))
    def curve(ex,c,m,k,n):
        return [np.mean(curves[ex,c,m,k,str(t)]) for t in range(1,n+1)]
    def panel(label,title,n=2):
        fig,axs=plt.subplots(1,n,figsize=(12.8,4.55))
        fig.subplots_adjust(left=.069,right=.972,top=.72,bottom=.235,wspace=.31 if n==2 else .34)
        fig.text(.043,.89,label,fontsize=14,color=teal,weight="bold")
        fig.text(.136,.89,title,fontsize=16,weight="bold")
        for ax in axs:
            ax.grid(axis="y",color="#DBE5E7",lw=.7)
            ax.tick_params(length=0,pad=6)
            ax.set_axisbelow(True)
        return fig,axs
    def finish(fig,i,caption):
        fig.text(.043,.043,caption,fontsize=9.6,color="#466171")
        fig.savefig(root/("experiment%d.png"%i),facecolor="white",dpi=155)
        plt.close(fig)
    def legend(ax,**kwargs):
        ax.legend(frameon=False,fontsize=9,**kwargs)
    def bars(ax,labels,vals,colors):
        b=ax.bar(labels,vals,color=colors,width=.62)
        ax.bar_label(b,fmt="%.3f",padding=3,fontsize=9.3)
        ax.set_ylim(0,max(vals)*1.22)
    fig,axs=panel("实验一","带噪声的自我运动与地标校正")
    for ax,metric,title in zip(axs,["visible_error","spread"],["可见地标的定位误差","同一地标跨视角离散度"]):
        i=np.arange(4)
        for k,c,label,col in [(0,"turn","原地旋转",blue),(1,"walk","行走并旋转",teal)]:
            vals=[summary["E1",c,m,metric] for m in ["vision","raw","path","adaptive"]]
            bars1=ax.bar(i+(k-.5)*.36,vals,width=.34,color=col,label=label)
            ax.bar_label(bars1,fmt="%.3f",fontsize=8.1,padding=2)
        ax.set(xticks=i,xticklabels=["已知位姿","直接积分","运动 GRU","多地标校正"],ylabel="环境坐标单位")
        ax.set_ylim(0,max(ax.get_ylim())*1.24)
        ax.set_title(title,loc="left")
        legend(ax,ncol=2,loc="upper left")
    finish(fig,1,"已知位姿仅用作单帧参照。其余三组仅在起点获知真实位姿，运动量含有平移和转角噪声。")
    fig,(a,b)=panel("实验二","地标离开视野期间的记忆保持")
    for ax,c,label in [(a,"gap10","连续遮挡 10 帧后重现"),(b,"gap26","连续遮挡至第 32 帧")]:
        ax.axvspan(6.5,16.5 if c=="gap10" else 32.5,color="#E9F2F3")
        for m,name,col in [("legacy48","旧记忆模块",slate),("matched","双层 GRU",gold),
                           ("hold","最近一次",blue),("adaptive","自适应",teal)]:
            ax.plot(range(1,33),curve("E2",c,m,"error",32),label=name,color=col,lw=2)
        ax.set(xlim=(1,32.5),xlabel="轨迹帧号",ylabel="目标定位误差",xticks=[1,6,11,16,21,26,32])
        ax.set_ylim(0,ax.get_ylim()[1]*1.3)
        ax.set_title(label,loc="left")
        legend(ax,ncol=2,loc="upper left")
    finish(fig,2,"浅色背景为遮挡期。自适应模型在不可见时强制关闭更新门，因此静止目标的坐标误差保持不变。")
    fig,(a,b)=panel("实验三","连续证据和单帧异常对记忆更新的影响")
    keys=["plain_02","plain_10","plain_25","plain_50"]
    for c,label,col in [("moved5","真实移位",blue),("static5","静止",teal),("outlier5","末帧误报",red)]:
        a.plot(range(4),[summary["E3",c,m,"blank_error"] for m in keys],marker="o",lw=2,color=col,label=label)
    a.set(xticks=range(4),xticklabels=["2%","10%","25%","50%"],xlabel="训练中移位后的监督帧占比",ylabel="再遮挡误差")
    a.set_title("相同双层 GRU 在不同训练分布下的表现",loc="left")
    legend(a,loc="upper right")
    for j,(m,name,col) in enumerate([("mean5","五次均值",slate),("matched","双层 GRU",gold),("adaptive","自适应",teal)]):
        vals=[summary["E3",c,m,"blank_error"] for c in ["moved5","static5","outlier5","late_move5"]]
        b.bar(np.arange(4)+(j-1)*.25,vals,width=.235,color=col,label=name)
    b.set(xticks=range(4),xticklabels=["持续移位","静止","末帧误报","末帧移位"],ylabel="再遮挡误差")
    b.set_title("重现五次，随后撤去视觉八帧",loc="left")
    legend(b,loc="upper left")
    finish(fig,3,"右图最后两组的输入完全相同，评分位置不同。只有一帧变化时，保留旧记忆有助于抵抗误报，也会错过刚发生的真实移动。")
    fig,(a,b,c)=panel("实验四","多地标可靠性与视觉线索冲突",3)
    for m,label,col in [("stable_confidence","固定地标",teal),("volatile_confidence","易移动地标",red)]:
        a.plot(range(1,49),curve("E4","intact","adaptive",m,48),label=label,color=col,lw=2)
    a.axvline(8.5,color=slate,ls="--",lw=1)
    a.set(xlabel="轨迹帧号",ylabel="平均置信度",ylim=(-.04,1.08))
    a.set_title("初始位置仍可信的程度",loc="left")
    legend(a,loc="center right")
    bars(b,["全部可见","遮固定","遮易动"],[summary["E4",x,"adaptive","pose_error"]
         for x in ["intact","hide_stable","hide_volatile"]],[teal,red,blue])
    b.set(ylabel="自身位置误差")
    b.set_title("移除四个地标",loc="left")
    ks=[0,15,30,60,90]
    for m,name,col in [("uniform","等权配准",gold),("adaptive","自适应",teal)]:
        c.plot(ks,[summary["E4","conflict%d"%x,m,"yaw_bias"] for x in ks],label=name,color=col,lw=2,marker="o")
    c.set(xticks=ks,xlabel="施加的视觉旋转（度）",ylabel="朝向有符号偏差（度）")
    c.set_title("视觉与运动线索冲突",loc="left")
    legend(c,loc="upper left")
    finish(fig,4,"每条轨迹随机分配四个固定地标和四个易移动地标。右图使用全景观测以控制可见数量。大冲突下模型倾向退回路径积分。")
    fig,(a,b,c)=panel("实验五","更新相关单元的选择性与损伤效应",3)
    units=table(root/"units.csv")
    seed=units[0]["seed"]
    units=[u for u in units if u["seed"]==seed]
    for u,col in zip(sorted(units,key=lambda u:-float(u["direction_index"]))[:3],[teal,gold,blue]):
        a.plot(range(0,361,45),[float(u["direction%d"%(i%360)]) for i in range(0,361,45)],
               marker=".",lw=1.8,label="单元 "+u["unit"],color=col)
    a.set(xticks=[0,90,180,270,360],xlabel="地标环境方位（度）",ylabel="第六帧平均激活")
    a.set_title("方位调谐示例",loc="left")
    a.set_ylim(a.get_ylim()[0],a.get_ylim()[1]+.32*np.ptp(a.get_ylim()))
    legend(a,loc="upper left",ncol=2)
    pcs=table(root/"pca.csv")
    for cond,name,col in [("static","静止",slate),("moved","移位",teal)]:
        trace=np.array([[float(row[k]) for k in ["pc1","pc2"]] for row in pcs
                        if row["seed"]==seed and row["condition"]==cond])
        b.plot(*trace.T,marker=".",color=col,lw=1.6,label=name)
        b.scatter(*trace[-1],marker="s",s=39,color=col)
    b.set(xlabel="PC1 (%.1f%%)"%(100*float(pcs[0]["var1"])),ylabel="PC2 (%.1f%%)"%(100*float(pcs[0]["var2"])))
    b.set_title("同一轨迹的隐藏状态",loc="left")
    legend(b)
    for typ,name,col in [("random","随机置零",slate),("selective","定向置零",red)]:
        vals=[summary["E5","moved","intact","blank_error"]]+[summary["E5","moved",typ+str(i),"blank_error"] for i in [10,30,50]]
        c.plot([0,10,30,50],vals,marker="o",lw=2,label=name,color=col)
    c.set(xticks=[0,10,30,50],xlabel="上层单元置零比例（%）",ylabel="移位后再遮挡误差",ylim=(0,None))
    c.set_title("定向损伤与等量随机损伤",loc="left")
    legend(c,loc="upper left")
    finish(fig,5,"前两图展示权重种子 "+seed+"。PCA 方块为第 23 帧。右图在独立测试集统计，随机对照每个比例使用八组掩码，损伤仅作用于记忆更新通路。")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HOME)
    draw(p.parse_args().out)
