"""Generate the Chinese course report from verified experiment CSV files (ReportLab)."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


def records(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


class Report:
    def __init__(self,path):
        self.c = canvas.Canvas(str(path),pagesize=A4)
        self.w,self.h = A4
        self.c.setTitle("视角、遮挡与新证据对地标空间记忆的影响")
        self.x,self.width,self.page = 41,self.w-82,0

    def text(self,text,top,size=10.8,lead=17,ink="#223946",bold=False,left=None,width=None):
        style = ParagraphStyle("body",fontName="CJKbold" if bold else "CJK",fontSize=size,
                               leading=lead,textColor=HexColor(ink),wordWrap="CJK")
        p = Paragraph(escape(str(text)),style)
        _,h = p.wrap(width or self.width,self.h)
        p.drawOn(self.c,self.x if left is None else left,self.h-top-h)
        return top+h

    def begin(self,section,title,subtitle):
        self.page+=1
        self.text("计算神经科学课程实验     /     压后皮层与视觉导航",31,9,14,"#126B62",True)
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

    def end(self):
        c=self.c
        c.setStrokeColor(HexColor("#D4E3E2"))
        c.line(self.x,47,self.w-self.x,47)
        c.setFillColor(HexColor("#536C75"))
        c.setFont("CJK",8)
        c.drawString(self.x,31,"二维五地标模拟  ·  距离以环境坐标单位表示")
        c.drawRightString(self.w-self.x,31,"%d / 5"%self.page)
        c.showPage()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf",type=Path,default=Path("RSC_protocol_report.pdf"))
    parser.add_argument("--font",default="C:/Windows/Fonts/Deng.ttf")
    parser.add_argument("--bold-font",default="C:/Windows/Fonts/Dengb.ttf")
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
    def ci(prefix):
        row=next(r for r in eff if r["contrast"]==prefix)
        return "%.3f，95%% 区间 [%.3f, %.3f]"%tuple(float(row[k]) for k in ("difference","ci025","ci975"))
    rep=Report(a.pdf)
    rep.begin("研究方法","视角、遮挡与新证据如何影响地标记忆","三项配对模拟实验  |  5 个地标  ·  120° 水平视野  ·  每种条件 512 条测试轨迹")
    rep.heading("研究问题与神经科学背景",165)
    rep.text("小鼠压后皮层（RSC）中的地标表征与视觉、运动和空间信息的整合有关 [1]。啮齿动物记录也提示 RSC 编码身体与环境参照系的组合 [2]。本项目用可控的坐标估计任务检验三种计算功能：转身时定位、看不见时保持、地标移位后更新。",195)
    rep.heading("观察者、地标和网络分别知道什么",273)
    rep.text("每条轨迹含五个身份已知的地标。观察者可原地转身，也可前后、侧向移动。地标相对头向处于左右各 60° 内且未被遮挡时，才输出带高斯噪声的身体坐标（每轴标准差 0.04）。不可见时，身体坐标和可见标记均为零。环境向编码器直接提供自身位置以及朝向的正弦和余弦。",302)
    rep.text("单帧网络用两个 64 单元隐藏层预测地标的环境坐标。去朝向对照保留同样的网络尺寸和自身位置输入。GRU 接收可见标记和可见时的单帧坐标估计，隐藏层为 48 维；五个地标共享权重，各有独立记忆。目标真值只参与训练监督与测试评分。",381)
    rep.heading("如何避免把同一条轨迹算作多次独立实验",460)
    rep.text("本次评估使用随项目提供的权重。训练、验证分别使用 1,024、384 条模拟轨迹，由验证误差选择权重。三个初始化（7、19、43）在同一批配对测试场景上评估。实验一、二、三的数据种子分别为 303、304、305。测试时冻结所有权重，试次内仅更新隐藏状态。",489)
    rep.text("全文的定位误差是预测与真实二维坐标间的欧氏距离。先在每个模型种子内对轨迹取均值，再对三个种子等权平均。差值区间先平均同一轨迹的三个种子，再配对重抽 512 条轨迹 4,000 次；区间反映测试场景抽样差异。",558)
    rep.heading("研究依据",644)
    rep.text("[1] Fischer LF, Mojica Soto-Albors R, Buck F, Harnett MT. Representation of visual landmarks in retrosplenial cortex. eLife, 2020, 9, e51458. DOI 10.7554/eLife.51458.",673,9.4,15)
    rep.text("[2] Alexander AS, Nitz DA. Retrosplenial cortex maps the conjunction of internal and external spaces. Nature Neuroscience, 2015, 18, 1143–1151. DOI 10.1038/nn.4058.",713,9.4,15)
    rep.end()

    rep.begin("实验一","转身后能否把地标放回同一处","同一场景中保持地标不动。原地旋转是主条件，边走边转用于检验移动时的表现。")
    rep.text("观察者沿顺时针或逆时针方向依次取 32 个等距朝向，覆盖一圈。仅对可见地标计算单帧定位误差。跨视角离散度按同一轨迹、同一地标计算：先求各可见视角下预测坐标的均值，再求各预测点到该均值的平均距离。",159)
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
    rep.table(468,["原地旋转","-60° 至 -30°","-30° 至 0°","0° 至 30°","30° 至 60°"],
              [[l]+[angle(k,left) for left in ranges] for k,l in labs[:2]],widths=[106,104,102,100,101])
    rep.heading("如何理解这两个指标",574)
    rep.text("原地旋转时，含朝向减去无朝向的定位误差为 "+ci("E1 rot: heading minus no heading")+"。离散度差值为 "+ci("E1 rot: heading minus no heading (spread)")+"。一个模型即使总把地标估计在同一个错误的位置，也能有很小的离散度。",605)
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
    rep.table(256,["模型","看完 A｜对 A","未见 B｜对 B","第 5 次｜对 B","再遮挡｜均值"],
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

    rep.begin("实验三 / 综合","需要看多少次才能稳定","分别评估地标可见时的定位稳定性及再次遮挡后的位置保持能力。")
    rep.text("可见稳定：连续 3 次可见估计的误差均 < 0.15。保持稳定：从第 k 次观察开始撤去视觉，随后 8 帧误差均 < 0.15。逐次计算在该 k 达标的比例；另计算每个模型–轨迹组合首次达标的次数。截至第 32 次仍未达标的组合按右删失处理。",154)
    rep.heading("移位条件下，可更新 GRU 的稳定性",225)
    rep.table(254,["观察 B 的次数","可见误差","可见稳定率","再遮挡均误差","保持稳定率"],
              [[str(k),cue("moved","gru",k,"visible"),cue("moved","gru",k,"visible_pass_rate",True),
                cue("moved","gru",k,"blank_mean"),cue("moved","gru",k,"pass_rate",True)] for k in (5,10,16,32)],
              widths=[107,93,104,104,105],rowh=23)
    v=times["moved","gru","visible"]
    r=times["moved","gru","retained"]
    rep.text("可见稳定的首次达标中位数为 "+v["median_first_pass"]+" 次；保持稳定的中位数在 32 次内未达到，%.2f%% 的模型–轨迹组合在 1–32 次的任何一次都未达标。两个指标均未达到同一次观察有 80%% 通过的群体门槛。" % (100*float(r["never_by_32"])),390)
    rep.text("五次观察后，位置不变对照的 GRU 保持稳定率为 "+cue("static","gru",5,"pass_rate",True)+"，移位后为 "+cue("moved","gru",5,"pass_rate",True)+"。保存最近观察在移位后只看一次的保持稳定率为 "+cue("moved","hold",1,"pass_rate",True)+"，说明仅凭当前输入已有较准确的新位置线索。",453)
    rep.heading("训练中有多少次机会学习位置更新",525)
    ct=protocol["training_counts"]
    rep.text("训练集中，移位后重新见到目标的轨迹通道只有 %d 条。移位后可监督的地标帧为 %s / %s（%.2f%%）。这一分布与模型偏向保留旧位置的表现相符。若要证明训练分布是原因，需要单独操纵移位训练比例。较长证据序列的总长度达到 50 帧，超过原训练长度 32 帧，属于外推。" % (ct["moved_then_seen_tracks"],format(ct["supervised_after_move"],","),format(ct["supervised"],","),100*ct["supervised_after_move"]/ct["supervised"]),555)
    rep.heading("对三项研究预期的回答",658)
    rep.text("一，朝向线索明显改善定位，稳定性结论取决于运动条件和指标。二，历史记忆在地标不可见时有效保持位置。三，新证据可以修正估计，但现有 GRU 不能在多数移位试次中可靠保持新位置。这些结论限于已知自身位姿和地标身份的模拟观察者；本研究没有拟合神经元记录。",688)
    rep.end()
    rep.c.save()


if __name__=="__main__":
    main()
