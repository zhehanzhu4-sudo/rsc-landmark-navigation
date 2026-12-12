"""Render the course report from the three experiment summaries and figures."""
import argparse
import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image
from reportlab.lib.colors import HexColor as color
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results_fov5"))
    p.add_argument("--pdf", type=Path, default=Path("RSC_五地标移动实验报告.pdf"))
    p.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/Deng.ttf"))
    p.add_argument("--bold-font", type=Path, default=Path("C:/Windows/Fonts/Dengb.ttf"))
    return p.parse_args()


def main():
    args = arguments()
    for name, f in (("Body",args.font),("Bold",args.bold_font)):
        if not f.is_file():
            raise FileNotFoundError("Supply a CJK TrueType font with --font and --bold-font")
        pdfmetrics.registerFont(TTFont(name,str(f)))
    root = args.out
    summary = {}
    for f in sorted(root.glob("experiment*/summary.csv")):
        with f.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                key = (r["experiment"],r["condition"],r["model"],r["metric"],int(r["index"]))
                summary[key] = float(r["mean"]), float(r["sd_across_seeds"])
    def val(*key):
        return summary[key][0]
    def number(*key):
        return "{:.3f}".format(val(*key))
    args.pdf.parent.mkdir(parents=True,exist_ok=True)
    c = canvas.Canvas(str(args.pdf), pagesize=A4)
    c.setTitle("有限水平视野中的五地标空间记忆")
    w,h = A4
    x0, width = 43, w-86
    dark, ink, teal, muted = "#18333D", "#253C46", "#086D67", "#4F6873"

    def para(value, size, bold=False, shade=ink, leading=None):
        s=ParagraphStyle("p",fontName="Bold" if bold else "Body",fontSize=size,
                         leading=leading or 1.55*size,wordWrap="CJK",textColor=color(shade))
        return Paragraph(escape(str(value)),s)
    def txt(value, y, size=11, bold=False, shade=ink, x=None, available=None):
        p = para(value,size,bold,shade)
        _,height=p.wrap(available or width,750)
        p.drawOn(c,x0 if x is None else x,y-height)
        return y-height
    def page(section,title,subtitle):
        c.setFillColor(color(teal)); c.rect(x0,h-39,22,3,fill=1,stroke=0)
        txt(section,h-31,9,True,teal,x0+30,width-30)
        y=txt(title,h-58,22,True,dark)
        return txt(subtitle,y-7,11,False,muted)-16
    def title(s,y):
        return txt(s,y,13,True,teal)-5
    def end(npage,y):
        if y < 46:
            raise ValueError("Page {} is too long: {}".format(npage,y))
        c.setStrokeColor(color("#CFDCDD"));c.line(x0,38,w-x0,38)
        txt("计算神经学课程项目  ·  三项模拟实验",32,8.8,False,muted)
        c.setFont("Body",8.8);c.setFillColor(color(muted));c.drawRightString(w-x0,20,f"{npage} / 4")
        c.showPage()
    def table(rows,widths,y,size=10):
        cells=[[para(v,size,j==0,"#FFFFFF" if j==0 else ink,1.45*size)
                for v in row] for j,row in enumerate(rows)]
        t=Table(cells,colWidths=widths)
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),color(teal)),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[color("#EDF5F4"),color("#FFFFFF")]),
            ("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
            ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
        _,height=t.wrap(width,720);t.drawOn(c,x0,y-height);return y-height
    def figure(file,y,size=width):
        path=root/file
        with Image.open(path) as im: height=size*im.height/im.width
        c.drawImage(str(path),x0+(width-size)/2,y-height,width=size,height=height)
        return y-height

    meta = json.loads((root/"experiment1_rotation/run.json").read_text(encoding="utf-8"))
    for name in ("experiment2_occlusion", "experiment3_update"):
        if json.loads((root/name/"run.json").read_text(encoding="utf-8")) != meta:
            raise ValueError("Run evaluate.py with consistent settings across the three experiments.")
    conf = meta["training"]
    fov = meta["test_fov"]
    n, nseeds = meta["n_test"], len(meta["seeds"])
    y=page("模型与环境","有限水平视野中的五地标空间记忆",
           f"实验中的水平视野为 {fov:g}°。观察者在二维平面平移和转身，五个地标分别进入或离开视野。")
    y=title("观察者能看到什么",y)
    y=txt("每一帧先用地标的世界坐标减去观察者位置，再按朝向反向旋转，得到前后与左右坐标。只有地标与朝向的夹角不超过半视野角、且没有被实验遮挡时，该通道才返回带噪位置。重合点没有明确方位，记为不可见。",y)
    y=figure("demo.png",y-12,390)
    y=txt("图 1　上排给出路径、朝向、五个地标与视野扇区。实心点表示可见，空心点表示隐藏。下排仅绘制实际可见的地标。扇区半径仅用于绘图。",y-2,9,False,muted)
    y=title("已知信息和学习目标",y-12)
    y=table([["项目","设置"],
        ["移动与感知","在上一帧身体坐标系中执行前进、后退和侧移，再更新转角。无漂移里程计提供当前位置与朝向；没有深度或图像识别模块。"],
        ["五个记忆状态","地标身份已知，一个共享参数的 MLP 将可见观测转换为世界坐标，再由共享参数的 GRU 分别维护五个隐藏状态。各地标首次出现前不计定位损失。"],
        ["训练与测试",f"训练 {conf['n_train']} 条、验证 {conf['n_val']} 条、每条件测试 {n} 条序列，每段 32 帧；训练视野 {conf['fov']:g}°。使用 {nseeds} 个模型种子。表中误差为欧氏距离的跨种子均值。"]
        ],[112,width-112],y,10)
    end(1,y)

    y=page("实验一","转身和走动时的地标定位","比较原地转一圈与边走边转的配对场景。当前可见地标用于坐标转换评分；另跟踪一个起始可见目标的身体方位。")
    y=figure("experiment1_rotation/rotation.png",y)
    y=txt("图 2　左图为视野内可见观测的定位误差，右图为跟踪目标在全序列中的平均方位误差。角度比较使用当前观察者的真实位姿。",y-3,9,False,muted)
    y=title("可见时定位与跨帧追踪",y-15)
    rows=[["指标","原地旋转","边走边转"]]
    for label,k,m in [("可见的地标观测比例","sensor","visible_fraction"),("带朝向 MLP 定位误差","frame","error"),
                      ("无朝向 MLP 定位误差","no_heading","error"),("解析坐标转换误差","geometry","error"),
                      ("最近身体方位直接保持（度）","last_body","bearing_deg"),
                      ("最近世界位置加当前位姿（度）","hold","bearing_deg"),
                      ("GRU 世界位置加当前位姿（度）","gru","bearing_deg")]:
        vals = [val("rotation",c,k,m,0) for c in ("visible","walking")]
        rows.append([label]+[("{:.1%}" if m=="visible_fraction" else "{:.3f}").format(v) for v in vals])
    y=table(rows,[230,140,width-370],y)
    y=title("怎样解释",y-13)
    y=txt("观察者转身后，保留上次身体方向会给出过时的答案。保存世界位置并用当前位姿换算，可以随观察者的平移和旋转更新地标方位。这个比较检验记忆与已知位姿的配合；不能据此推断模型能自主估计位姿。",y)
    end(2,y)

    y=page("实验二","遮挡期间的位置保持","每条序列随机指定五个地标中的一个作为观察目标。为准确控制遮挡时长，采用让该目标保持在几何视野内的短轨迹，其余四个地标仍逐帧独立计算可见性。")
    y=figure("experiment2_occlusion/occlusion.png",y)
    y=txt("图 3　左图考察目标持续缺失时的误差。右图对齐正常可见、遮挡 5 帧、遮挡 10 帧及持续遮挡四种情况。",y-4,9,False,muted)
    rows=[["取值时刻","单帧 MLP","最后世界位置","GRU"]]
    for label,e,cond,m,t in [("全程可见，第 16 帧","occlusion","normal","trial_curve",16),
            ("连续遮挡第 5 帧","occlusion","lasting","error",5),
            ("连续遮挡第 10 帧","occlusion","lasting","error",10),
            ("连续遮挡第 26 帧","occlusion","lasting","error",26),
            ("遮挡 10 帧后重现首帧","recovery","long","error",1),
            ("重现第 5 帧","recovery","long","error",5)]:
        rows.append([label]+[number(e,cond,k,m,t) for k in ("frame","hold","gru")])
    y=table(rows,[180,103,123,width-406],y-10)
    y=title("读出隐藏状态",y-13)
    y=txt("在 768 条独立的模拟训练用序列上拟合线性探针。在持续遮挡的第 10 和第 26 帧，探针对目标坐标的测试误差分别为 "+number("occlusion","lasting","probe","error",10)+" 和 "+number("occlusion","lasting","probe","error",26)+"。地标静止时，保留最后一次世界位置也是有竞争力的参照。",y)
    end(3,y)

    y=page("实验三","移动一个地标后的记忆更新","第 1–6 帧观察原位置 A，第 7–10 帧遮挡目标并移至 B。B 出现 1–5 帧后再次遮挡，在随后的 8 帧评分。每次只有目标改变位置。")
    y=figure("experiment3_update/update.png",y)
    y=txt("图 4　左图展示提供 5 帧新证据时的误差变化。右图显示在第二次遮挡的 8 帧中，误差始终小于 0.15 的试次比例。",y-4,9,False,muted)
    rows=[["B 出现帧数","GRU 误差","最后世界位置","冻结旧状态","GRU 达标率"]]
    for i in range(1,6):
        cond="moved_"+str(i)
        rows.append([str(i)]+[number("update",cond,k,"second_blank_error",0) for k in ("gru","hold","frozen")]
                    +["{:.1%}".format(val("update",cond,"gru","stable_fraction",0))])
    y=table(rows,[98,94,115,99,width-406],y-10)
    rates=[val("update","moved_"+str(i),"gru","stable_fraction",0) for i in range(1,6)]
    reached=next((i for i,v in enumerate(rates,1) if v>=.8),None)
    y=title("结论与适用条件",y-12)
    s="在已测的 1–5 帧内，GRU 没有达到 80% 的试次达标标准。" if reached is None else f"首次达到 80% 试次达标标准的条件为 {reached} 帧。"
    y=txt(s+"作为对照，如果目标仍留在原位，重现 3 帧后，正常 GRU 的误差为 "+number("update","static_3","gru","second_blank_error",0)+"。有限视野、平移、训练样本与布局均有变化，旧版本和本版本的差异不能单独归因于视野角。",y)
    end(4,y)
    c.save()
    print(args.pdf)


if __name__=="__main__":
    main()
