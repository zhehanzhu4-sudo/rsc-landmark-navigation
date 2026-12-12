"""Generate the Chinese course report from verified experiment CSV files (ReportLab)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

# 兼容旧版 Python hashlib 与新版 ReportLab 的 usedforsecurity 参数。
_original_md5 = hashlib.md5
try:
    _original_md5(b"", usedforsecurity=False)
except TypeError:
    def _compatible_md5(data=b"", **kwargs):
        return _original_md5(data)
    hashlib.md5 = _compatible_md5

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph


def records(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


class Report:
    def __init__(self,path,total_pages=9):
        self.c = canvas.Canvas(str(path),pagesize=A4)
        self.w,self.h = A4
        self.c.setTitle("视角、遮挡与新证据对地标空间记忆的影响")
        self.x,self.width,self.page,self.total_pages = 41,self.w-82,0,total_pages

    def text(self,text,top,size=10.8,lead=17,ink="#223946",bold=False,left=None,width=None):
        style = ParagraphStyle("body",fontName="CJKbold" if bold else "CJK",fontSize=size,
                               leading=lead,textColor=HexColor(ink),wordWrap="CJK")
        p = Paragraph(escape(str(text)),style)
        _,h = p.wrap(width or self.width,self.h)
        p.drawOn(self.c,self.x if left is None else left,self.h-top-h)
        return top+h

    def begin(self,section,title,subtitle):
        self.page+=1
        self.text("压后皮层与视觉导航     /     地标空间记忆模拟",31,9,14,"#126B62",True)
        self.text(section,31,9,14,"#496775",False,self.w-117,79)
        self.c.setStrokeColor(HexColor("#B7CFCB"))
        self.c.line(self.x,self.h-53,self.w-self.x,self.h-53)
        self.text(title,70,23,31,"#15343B",True)
        self.text(subtitle,114,11,17,"#4A6470")

    def heading(self,text,top):
        self.text(text,top,13,21,"#105C56",True)

    def table(self,top,labels,rows,widths=None,rowh=26):
        widths = widths or [self.width/len(labels)]*len(labels)
        for i,row in enumerate([labels]+rows):
            x = self.x
            for j,(val,w) in enumerate(zip(row,widths)):
                self.c.setFillColor(HexColor("#DDEFEA" if i==0 else "#F3F7F7" if i%2 else "#FFFFFF"))
                self.c.rect(x,self.h-top-rowh,w,rowh,stroke=0,fill=1)
                self.text(val,top+4,9.4,13.4,"#21434A",i==0 or j==0,x+6,w-12)
                x+=w
            top+=rowh
        self.c.setStrokeColor(HexColor("#D4E3E2"))
        self.c.line(self.x,self.h-top,self.w-self.x,self.h-top)
        return top

    def plot(self,top,height,ks,lines,yticks,xlabel,ylabel,xticks,guide=None):
        c=self.c
        x0,x1=self.x+44,self.w-self.x-7
        y0=self.h-top-height+30
        y1=self.h-top-23
        def xx(k):
            return x0+(k-min(ks))*(x1-x0)/(max(ks)-min(ks))
        def yy(v):
            return y0+(v-min(yticks))*(y1-y0)/(max(yticks)-min(yticks))
        c.setFont("CJK",8.5)
        c.setFillColor(HexColor("#45616A"))
        c.drawString(self.x,self.h-top-9,ylabel)
        for v in yticks:
            c.setStrokeColor(HexColor("#D6E0E1"))
            c.setLineWidth(.35)
            c.line(x0,yy(v),x1,yy(v))
            c.drawRightString(x0-7,yy(v)-3,str(v))
        for k in xticks:
            c.drawCentredString(xx(k),y0-13,str(k))
        c.drawCentredString((x0+x1)/2,y0-27,xlabel)
        if guide is not None:
            c.saveState()
            c.setDash(3,2)
            c.setStrokeColor(HexColor("#647680"))
            c.line(x0,yy(guide),x1,yy(guide))
            c.restoreState()
        lx=x0+76
        for label,series,col in lines:
            c.setStrokeColor(HexColor(col))
            c.setLineWidth(1.8)
            p=c.beginPath()
            for i,(k,v) in enumerate(zip(ks,series)):
                if i==0: p.moveTo(xx(k),yy(v))
                else: p.lineTo(xx(k),yy(v))
            c.drawPath(p)
            c.line(lx,self.h-top-7,lx+13,self.h-top-7)
            c.drawString(lx+17,self.h-top-10,label)
            lx+=pdfmetrics.stringWidth(label,"CJK",8.5)+31

    def bars(self,top,height,groups,series,yticks,ylabel):
        c=self.c
        x0,x1=self.x+44,self.w-self.x-7
        y0=self.h-top-height+30
        y1=self.h-top-23
        def yy(value):
            return y0+(value-min(yticks))*(y1-y0)/(max(yticks)-min(yticks))
        c.setFont("CJK",8.5)
        c.setFillColor(HexColor("#45616A"))
        c.drawString(self.x,self.h-top-9,ylabel)
        for value in yticks:
            c.setStrokeColor(HexColor("#D6E0E1"))
            c.setLineWidth(.35)
            c.line(x0,yy(value),x1,yy(value))
            c.drawRightString(x0-7,yy(value)-3,str(value))
        group_width=(x1-x0)/len(groups)
        bar_width=group_width/(len(series)+1)
        for group_index,group in enumerate(groups):
            center=x0+(group_index+.5)*group_width
            c.drawCentredString(center,y0-14,group)
            for series_index,(label,values,color) in enumerate(series):
                left=center+(series_index-(len(series)-1)/2)*bar_width-bar_width*.39
                c.setFillColor(HexColor(color))
                c.rect(left,y0,bar_width*.78,yy(values[group_index])-y0,stroke=0,fill=1)
        legend_x=x0+54
        for label,values,color in series:
            c.setFillColor(HexColor(color))
            c.rect(legend_x,self.h-top-12,12,5,stroke=0,fill=1)
            c.setFillColor(HexColor("#45616A"))
            c.drawString(legend_x+16,self.h-top-14,label)
            legend_x+=pdfmetrics.stringWidth(label,"CJK",8.5)+39

    def image(self,path,top,height):
        image=ImageReader(str(path))
        iw,ih=image.getSize()
        width=min(self.width,height*iw/ih)
        actual_height=width*ih/iw
        left=self.x+(self.width-width)/2
        self.c.drawImage(image,left,self.h-top-actual_height,width,actual_height,
                         preserveAspectRatio=True,mask="auto")
        return top+actual_height

    def end(self):
        c=self.c
        c.setStrokeColor(HexColor("#D4E3E2"))
        c.line(self.x,47,self.w-self.x,47)
        c.setFillColor(HexColor("#536C75"))
        c.setFont("CJK",8)
        c.drawString(self.x,31,"二维五地标模拟  ·  距离以环境坐标单位表示")
        c.drawRightString(self.w-self.x,31,"%d / %d"%(self.page,self.total_pages))
        c.showPage()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf",type=Path,default=Path("RSC_protocol_report.pdf"))
    parser.add_argument("--font",default="C:/Windows/Fonts/msyh.ttc")
    parser.add_argument("--bold-font",default="C:/Windows/Fonts/msyhbd.ttc")
    a=parser.parse_args()
    for name,path in (("CJK",a.font),("CJKbold",a.bold_font)):
        pdfmetrics.registerFont(TTFont(name,path))
    base=Path("results_fov5")
    strict=base/"strict_protocol"
    data={(r["experiment"],r["condition"],r["model"],r["metric"],int(r["index"])):float(r["mean"])
          for r in records(base/"summary.csv")}
    def num(*key):
        return "%.3f"%data[key]
    cues={(r["condition"],r["model"],int(r["cues"])):r for r in records(strict/"cue_summary.csv")}
    def cue(cond,key,k,col,pct=False):
        v=float(cues[cond,key,k][col])
        return ("%.2f%%"%(100*v)) if pct else "%.3f"%v
    times={(r["condition"],r["model"],r["endpoint"]):r for r in records(strict/"time_to_stability.csv")}
    protocol=json.loads((strict/"protocol.json").read_text(encoding="utf-8"))
    eff=records(strict/"paired_effects.csv")
    representation=base/"representation_analysis"
    pose=base/"pose_ablation"
    rep_summary={(r["variable"],int(r["frame"])):float(r["mean"])
                 for r in records(representation/"summary.csv")}
    recurrent={(r["condition"],int(r["hidden_frame"])):float(r["mean_error"])
               for r in records(representation/"recurrent_intervention_summary.csv")}
    ablation={r["condition"]:float(r["mean_error"])
              for r in records(representation/"ablation_summary.csv")}
    update={(r["metric"],int(r["frame"])):float(r["mean"])
            for r in records(representation/"update_trajectory_summary.csv")}
    pose_summary={(r["condition"],r["model"]):float(r["mean_error"])
                  for r in records(pose/"summary.csv")}
    def ci(prefix):
        row=next(r for r in eff if r["contrast"]==prefix)
        return "%.3f，95%% 区间 [%.3f, %.3f]"%tuple(float(row[k]) for k in ("difference","ci025","ci975"))
    rep=Report(a.pdf)
    rep.begin("研究方法","视角、遮挡与新证据对地标空间记忆的影响","三项配对行为实验  |  循环神经网络模拟  |  每种条件 512 条测试轨迹")
    rep.heading("项目背景",165)
    rep.text("压后皮层（RSC）参与空间认知、导航和记忆，并与海马等空间认知区域存在联系。导航时，个体需要把当前视觉地标、自身朝向与运动信息、过去形成的环境记忆结合起来。RSC 地标表征与视觉、运动和空间信息整合有关 [1]，神经记录也提示它编码身体参照系与环境参照系的组合 [2]。",195,10.5,16)
    rep.heading("研究目的与核心问题",286)
    rep.text("本项目建立一个受 RSC 空间信息整合功能启发的人工神经网络，研究身体参照系中的视觉地标怎样转换为环境坐标，以及视觉输入中断或地标位置改变时，空间表征怎样保持和更新。三个实验依次检验视角变化、地标遮挡和新证据更新；补充分析再检查隐藏状态与位姿输入的作用。",316,10.5,16)
    rep.heading("观察者、地标和网络分别知道什么",410)
    rep.text("每条轨迹生成五个身份已知的地标。观察者可原地转身，也可前后、侧向移动。地标处于左右各 60° 的视野内且未被遮挡时，才输出带高斯噪声的身体坐标（每轴标准差 0.04）；不可见时，身体坐标和可见标记均为零。",440,10.3,15.5)
    rep.text("单帧网络根据身体坐标、自身位置和朝向预测地标环境坐标。GRU 接收可见标记和可见时的单帧估计，48 维隐藏状态保存历史信息；五个地标共享权重，各有独立记忆。目标真值只参与训练监督与测试评分。",513,10.3,15.5)
    rep.heading("训练、测试和统计",591)
    rep.text("训练和验证分别使用 1,024、384 条轨迹。三个初始化（7、19、43）在同一批配对测试场景上评估，测试时冻结权重。每种条件包含 512 条轨迹；定位误差为预测与真实二维坐标间的欧氏距离。差值区间对配对轨迹重抽 4,000 次。模型是计算层面的简化，不代表真实 RSC 神经回路的完整复刻。",621,10.2,15.2)
    rep.text("[1] Fischer et al. Representation of visual landmarks in retrosplenial cortex. eLife, 2020, e51458.",733,8.3,12)
    rep.text("[2] Alexander & Nitz. Retrosplenial cortex maps the conjunction of internal and external spaces. Nature Neuroscience, 2015.",754,8.3,12)
    rep.end()

    rep.begin("实验一","转身后能否把地标放回同一处","同一场景中保持地标不动。原地旋转是主条件，边走边转用于检验移动时的表现。")
    rep.text("观察者沿顺时针或逆时针方向依次取 32 个等距朝向，覆盖一圈。只有进入视野的地标参与单帧定位评分。跨视角离散度按同一轨迹、同一地标计算：先求各可见视角下预测坐标的均值，再求各预测点到该均值的平均距离。",159)
    rep.heading("定位到真值的误差与跨视角离散度",232)
    labs=[("frame","含朝向 MLP"),("no_heading","去朝向 MLP"),("geometry","解析坐标变换")]
    rep.table(264,["模型","原地｜误差","原地｜离散度","移动｜误差","移动｜离散度"],
              [[label]+[num("rotation",cond,key,m,0) for cond in ("visible","walking") for m in ("error","spread")]
               for key,label in labs],widths=[120,97,99,97,100])
    rep.text("解析基准将带噪声的身体坐标按当前朝向旋转，再加上自身位置。它衡量同一份传感输入在已知几何变换下可以达到的定位精度。",381,9.8,15,"#526A72")
    rep.heading("视野边缘与中央分别比较",436)
    bearings=records(strict/"by_view_angle.csv")
    ranges=sorted({float(r["left_deg"]) for r in bearings})
    def angle(key,left):
        return "%.3f"%mean(float(r["error"]) for r in bearings if r["model"]==key and float(r["left_deg"])==left)
    rep.table(468,["原地旋转","−60° 至 −30°","−30° 至 0°","0° 至 30°","30° 至 60°"],
              [[l]+[angle(k,left) for left in ranges] for k,l in labs[:2]],widths=[106,104,102,100,101])
    rep.heading("如何理解这两个指标",574)
    rep.text("原地旋转时，加入朝向的定位误差差值为 "+ci("E1 rot: heading minus no heading")+"。但跨视角离散度差值为 "+ci("E1 rot: heading minus no heading (spread)")+"。一个模型即使总把地标估计在同一个错误的位置，也能有很小的离散度。",605)
    rep.text("因此，第一项预期在定位准确性上得到支持。原地转身条件没有观察到离散度降低；边走边转时，含朝向模型的误差和离散度均较小。",690)
    rep.end()

    rep.begin("实验二","地标离开视觉输入后还记得多准","目标位置固定。配对条件共享轨迹、地标与观测噪声，只改变目标的遮挡时程。")
    rep.text("前 6 帧可见，随后分别持续可见、遮挡 5 帧、遮挡 10 帧或遮挡至第 32 帧。无记忆模型每帧重新估计；固定规则记忆在不可见时保持最近一次可见坐标；GRU 可根据输入或空白继续更新。同一条件下三者使用相同的视觉信息。",154)
    rep.heading("遮挡、重新出现与持续缺失时的位置误差",222)
    points=[("normal",16,"正常｜第 16 帧"),("short",11,"短遮挡｜第 5 帧"),("long",16,"长遮挡｜第 10 帧"),
            ("long",17,"长遮挡｜重现第 1 帧"),("long",21,"长遮挡｜重现第 5 帧"),("lasting",32,"持续缺失｜第 26 帧")]
    rep.table(251,["测试时刻","无记忆","固定规则记忆","可更新 GRU"],
              [[l]+[num("occlusion",c,k,"trial_curve",t) for k in ("frame","hold","gru")] for c,t,l in points],
              widths=[195,92,119,107],rowh=22)
    rep.text("长遮挡后，GRU 重现第 1、5 帧的误差分别为 "+num("recovery","long","gru","error",1)+"、"+num("recovery","long","gru","error",5)+"；同期连续可见对照为 "+num("occlusion","normal","gru","trial_curve",17)+"、"+num("occlusion","normal","gru","trial_curve",21)+"。重现时误差有短暂波动，五帧后已接近对照。",419,10.3,16)
    rep.heading("隐藏状态怎样改变",477)
    ks=list(range(6,33))
    styles=[("normal","持续可见","#344F82"),("short","遮挡 5 帧","#C27A27"),("long","遮挡 10 帧","#128276"),("lasting","持续缺失","#8B5480")]
    lines=[(l,[data["occlusion",c,"gru","hidden_l2_from_frame6",t] for t in ks],col) for c,l,col in styles]
    rep.plot(509,147,ks,lines,[0,0.5,1,1.5,2,2.5],"整条轨迹的帧号","隐藏状态距离", [6,11,16,21,26,32])
    rep.text("曲线为 48 维隐藏状态相对第 6 帧的欧氏距离。持续缺失 26 帧后，状态距离达到 "+num("occlusion","lasting","gru","hidden_l2_from_frame6",32)+"，独立线性探针对地标位置的解码误差仍为 "+num("occlusion","lasting","probe","trial_curve",32)+"。探针仅在另 768 条遮挡轨迹上拟合。状态可以演化，同时保留可读出的位置信息。",676)
    rep.end()

    rep.begin("实验三","新观察能否修正已经形成的记忆","同一条轨迹先记住旧位置 A，再比较目标移到 B 与目标留在 A 的配对条件。")
    rep.text("第 1–6 帧观察 A，第 7–10 帧遮挡。移位条件下目标在遮挡中改变位置，第 11 帧开始连续看到 B。分别在第 k 次新观察后遮挡 8 帧。相同 k 的模型获得相同证据；不同 k 的轨迹共享同一段观察历史。对照组保持目标不动。",158)
    rep.heading("五次新观察前后的误差",226)
    keylabs=[("frame","无记忆"),("hold","保存最近观察"),("frozen","冻结 A 的 GRU"),("gru","可更新 GRU")]
    rep.table(256,["模型","看完 A｜对 A","未见 B｜对 B","第 5 眼｜对 B","再遮挡｜均值"],
              [[l]+[cue("moved",k,5,v) for v in ("old_A","pre_evidence","visible","blank_mean")] for k,l in keylabs],
              widths=[122,98,100,97,96],rowh=25)
    rep.text("冻结对照直接保留 GRU 看完 A 时的输出。与它相比，可更新 GRU 的再遮挡误差差值为 "+ci("E3 5 cues: GRU minus frozen")+"。与保存最近一次观察相比，GRU 误差差值为 "+ci("E3 5 cues: GRU minus hold")+"。",398)
    rep.heading("相同五次观察下，从看见到再遮挡的逐帧变化",473)
    ks=list(range(10,24))
    def trajectory(key):
        return [data["update","moved_5",key,"pre_evidence_error",0]]+[data["update","moved_5",key,"visible_error",j] for j in range(1,6)]+[data["update","moved_5",key,"second_blank_curve",j] for j in range(1,9)]
    lines=[(l,trajectory(k),col) for k,l,col in (("gru","可更新 GRU","#128276"),("hold","保存最近观察","#C27A27"),("frozen","冻结 A","#8B5480"))]
    rep.plot(505,154,ks,lines,[0,0.25,0.5,0.75,1],"整条轨迹的帧号","到新位置 B 的误差",[10,11,15,16,19,23])
    rep.text("第 11–15 帧为新证据期，第 16–23 帧为再遮挡期。五次新观察使 GRU 对 B 的误差降至 "+cue("moved","gru",5,"visible")+"；撤去视觉后，第 8 个空白帧的误差回升至 "+cue("moved","gru",5,"blank_last")+"。这说明模型已部分修正旧估计，保留新位置仍然困难。",682)
    rep.end()

    rep.begin("实验三 / 综合","需要看多少次才能稳定","保留原有达标标准；另评估地标持续可见时的稳定性，两者独立计数。")
    rep.text("可见稳定：连续 3 次可见估计的误差均 < 0.15。保持稳定：从第 k 次观察开始撤去视觉，随后 8 帧误差均 < 0.15。逐次计算在该 k 达标的比例；另计算每个模型–轨迹组合首次达标的次数。超过 32 次仍未达标者保留为右删失。",154)
    rep.heading("移位条件下，可更新 GRU 的稳定性",225)
    rep.table(254,["观察 B 的次数","可见误差","可见稳定率","再遮挡均差","保持稳定率"],
              [[str(k),cue("moved","gru",k,"visible"),cue("moved","gru",k,"visible_pass_rate",True),
                cue("moved","gru",k,"blank_mean"),cue("moved","gru",k,"pass_rate",True)] for k in (5,10,16,32)],
              widths=[107,93,104,104,105],rowh=23)
    v=times["moved","gru","visible"]
    r=times["moved","gru","retained"]
    rep.text("可见稳定的首次达标中位数为 "+v["median_first_pass"]+" 次；保持稳定的中位数在 32 次内未达到，%.2f%% 的模型–轨迹组合在 1–32 次的任何一次都未达标。两个指标均未达到同一次观察有 80%% 通过的群体门槛。" % (100*float(r["never_by_32"])),390)
    rep.text("五次观察后，位置不变对照的 GRU 保持稳定率为 "+cue("static","gru",5,"pass_rate",True)+"，移位后为 "+cue("moved","gru",5,"pass_rate",True)+"。保存最近观察在移位后只看一次的保持稳定率为 "+cue("moved","hold",1,"pass_rate",True)+"，说明仅凭当前输入已有较准确的新位置线索。",453)
    rep.heading("为何容易记住旧位置，却难以保持新位置",525)
    ct=protocol["training_counts"]
    rep.text("训练集中，移位后重新见到目标的轨迹通道只有 %d 条。移位后可监督的地标帧为 %s / %s（%.2f%%）。这一分布与模型偏向保留旧位置的表现相符。若要证明训练分布是原因，需要单独操纵移位训练比例。较长证据序列的总长度达到 50 帧，超过原训练长度 32 帧，属于外推。" % (ct["moved_then_seen_tracks"],format(ct["supervised_after_move"],","),format(ct["supervised"],","),100*ct["supervised_after_move"]/ct["supervised"]),555)
    rep.heading("综合回答",658)
    rep.text("方向锚点建立世界坐标基准，自身运动可以在短轨迹中维持坐标转换；循环状态保存不可见地标的位置，位置子空间受损会持续破坏后续记忆；新证据能够更新旧位置，更新过程渐进且会在再次遮挡后衰减。模型说明这些计算可以由人工循环网络实现，尚不能证明真实 RSC 使用相同的神经编码。",688)
    rep.end()

    rep.begin("讨论实验一","模型是否依赖每一帧的绝对位姿？","问题来源：模型持续获得世界位置和朝向，可能把坐标转换任务变得过于简单。")
    rep.heading("分析方法",155)
    rep.text("比较三种输入：模型每帧获得完整位姿；第二种只在第 1 帧获得初始方向，之后依靠前进、侧移和转向动作；第三种连初始方向也不提供。",185)
    pose_models=["full_pose","initial_heading_anchor","no_absolute_pose"]
    pose_labels=["完整位姿","初始方向 + 自身运动","完全无绝对位姿"]
    pose_colors=["#315e91","#007e71","#b94f45"]
    pose_conditions=["rotation","walk","lasting","update"]
    pose_series=[(label,[pose_summary[c,key] for c in pose_conditions],color)
                 for key,label,color in zip(pose_models,pose_labels,pose_colors)]
    rep.bars(253,205,["原地旋转","行走转向","长遮挡","A→B 更新"],pose_series,
             [0,0.4,0.8,1.2,1.6],"世界坐标误差")
    rep.heading("分析结果",474)
    rep.table(506,["模型","原地旋转","行走转向","长遮挡","A→B 更新"],
              [[label]+["%.3f"%pose_summary[c,key] for c in pose_conditions]
               for key,label in zip(pose_models,pose_labels)],widths=[153,88,91,88,93],rowh=24)
    rep.heading("结论",622)
    rep.text("模型不需要每一帧都知道绝对位姿。一次初始方向配合自身运动，已经能完成旋转、行走和长遮挡任务；完全没有初始方向时，地图在世界坐标系中的旋转方向无法确定。A→B 更新仍明显弱于完整位姿模型。",652)
    rep.text("连续绝对位姿可以取消，初始方向基准仍然必要；位置更新比维持静态地标更困难。",724,9.7,15,"#526A72")
    rep.end()

    rep.begin("讨论实验二","模型是真的记住了地标位置吗？","问题来源：实验只能看到遮挡时输出仍然准确，无法确认内部是否保存了位置记忆。")
    rep.heading("分析方法",155)
    rep.text("先用独立场景训练一个简单读取器，检查遮挡后能否从 GRU 隐藏状态读出地标位置；再删除位置相关状态，观察当前输出和之后 26 帧记忆是否受损。随机删除同样数量的状态方向作为对照。",185)
    rep.heading("分析结果",262)
    rep.table(294,["检查","结果","说明"],
              [["遮挡期地标位置","决定系数 %.3f"%rep_summary["world",32],"位置仍可线性读取"],
               ["地标身份负对照","准确率 %.1f%%"%(100*rep_summary["identity",32]),"接近五分类随机水平"],
               ["正常坐标输出","误差 %.3f"%ablation["normal"],"未干预基线"],
               ["删除位置读出子空间","误差 %.3f"%ablation["position_subspace_removed"],"当前输出显著受损"]],
              widths=[145,125,243],rowh=24)
    ks=list(range(1,27))
    recurrent_lines=[("正常状态",[recurrent["normal",k] for k in ks],"#315e91"),
                     ("删除位置状态",[recurrent["position_state_removed",k] for k in ks],"#b94f45"),
                     ("随机删除状态",[recurrent["random_state_removed",k] for k in ks],"#8b8b8b")]
    rep.plot(430,180,ks,recurrent_lines,[0,0.25,0.5,0.75,1],"干预后的遮挡帧","平均位置误差",[1,5,10,15,20,26])
    rep.heading("结论",650)
    rep.text("GRU 确实把地标位置保存在循环状态中。删除位置状态后，首个遮挡帧误差从 %.3f 升至 %.3f；第 26 帧仍为 %.3f。没有新视觉证据时，模型无法自行恢复这段位置记忆。"%(recurrent["normal",1],recurrent["position_state_removed",1],recurrent["position_state_removed",26]),680)
    rep.end()

    rep.begin("讨论实验三","模型怎样把旧位置 A 更新为新位置 B？","问题来源：实验只显示最终误差下降，没有说明更新从何时开始、完成多少、能保持多久。")
    rep.heading("分析方法",155)
    rep.text("移动与静止条件在前 10 帧完全相同。第 11–15 帧中，移动条件看到 B，静止条件继续看到 A。更新比例按输出在 A→B 方向上的投影计算：0 表示仍在 A，1 表示到达 B。",185)
    ks=list(range(1,33))
    lines=[("移动条件",[update["moved_progress",k] for k in ks],"#128276"),
           ("静止对照",[update["static_progress",k] for k in ks],"#9A6A25")]
    rep.plot(268,190,ks,lines,[0,0.25,0.5,0.75,1],"整条轨迹的帧号","从 A 到 B 的更新比例",[1,6,10,15,23,32])
    rep.heading("分析结果",468)
    frames=[10,11,15,23,32]
    labels=["新证据前","第 1 次看到 B","第 5 次看到 B","再遮挡第 8 帧","长期遮挡末帧"]
    rep.table(500,["阶段","隐藏状态距离","移动条件更新","静止条件更新"],
              [[label,"%.3f"%update["hidden_divergence",frame],"%.3f"%update["moved_progress",frame],"%.3f"%update["static_progress",frame]]
               for frame,label in zip(frames,labels)],widths=[165,116,116,116],rowh=24)
    rep.heading("结论",650)
    rep.text("新证据会逐步修改旧记忆：第一次看到 B 后更新 %.1f%%，连续看 5 次后达到 %.1f%%；再次遮挡后回落，到第 32 帧只保留 %.1f%%。更新没有完成，而且缺少视觉支持后会衰减。"%(100*update["moved_progress",11],100*update["moved_progress",15],100*update["moved_progress",32]),680)
    rep.end()

    rep.begin("总的结论","模型怎样建立、保持和更新地标空间记忆","三个主实验给出行为结果，补充分析解释内部状态和信息条件。")
    rep.heading("三个主实验回答了什么",165)
    rep.table(197,["问题","主要结果","结论"],
              [["视角变化","含朝向模型定位更准","朝向支持身体坐标到环境坐标的转换"],
               ["地标遮挡","GRU 在短遮挡和持续缺失中误差较低","历史状态可以维持不可见地标的位置"],
               ["新证据更新","连续观察 B 后误差下降，再遮挡后回升","模型能更新旧记忆，保持新位置仍然困难"]],
              widths=[112,178,223],rowh=30)
    rep.heading("补充问题带来了什么解释",340)
    rep.table(372,["补充问题","结果","解释"],
              [["隐藏状态保存什么","遮挡期位置决定系数约 0.49","地标位置在遮挡期间仍可读取"],
               ["位置状态是否有作用","循环干预 26 帧后误差仍为 0.836","位置子空间持续影响后续记忆"],
               ["更新怎样发生","第 1 次看到 B 更新 45.6%，第 5 次为 69.9%","更新渐进，并在再次遮挡后衰减"],
               ["持续绝对位姿是否必需","初始方向加自身运动接近完整位姿","短轨迹可依靠方向锚点和动作积分"]],
              widths=[135,185,193],rowh=30)
    rep.heading("综合计算解释",548)
    rep.text("初始方向为世界坐标提供基准，自身运动帮助观察者在移动过程中维持坐标转换。可见地标把当前位置写入循环状态；视觉输入消失后，位置相关状态继续支持定位。地标移动并重新出现时，新证据推动隐藏状态离开旧位置，但更新幅度有限，撤去视觉后还会逐渐回落。",579)
    rep.heading("结论边界",676)
    rep.text("这些结果说明人工循环网络可以实现坐标转换、遮挡记忆和新证据更新，也揭示了更新不足与长期衰减。模型使用二维合成环境、无噪声自身运动和已知地标身份，没有拟合真实神经活动，因此只能提供受 RSC 功能启发的计算解释，不能证明真实 RSC 采用相同机制。",707)
    rep.end()
    rep.c.save()


if __name__=="__main__":
    main()
