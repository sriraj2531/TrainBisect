"""Render the project report and evidence figures; requires reportlab/matplotlib."""

from pathlib import Path
import re
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, PageBreak, Image, Table, TableStyle, Preformatted, KeepTogether
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FIGURES = DOCS / "report_figures"
TEMP = ROOT / "artifacts" / "release" / "pdf"
BLUE, TEAL, GREY = "#18334f", "#087e8b", "#65758b"


def diagrams():
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    def draw(name, nodes, edges, height):
        fig, ax = plt.subplots(figsize=(10, height))
        ax.set(xlim=(0, 10), ylim=(0, height)); ax.axis("off")
        for x, y, label in nodes:
            ax.add_patch(FancyBboxPatch((x - 1.38, y - .39), 2.76, .78, boxstyle="round,pad=0.08", facecolor="#edf4f7", edgecolor=TEAL, linewidth=1.2))
            ax.text(x, y, label, ha="center", va="center", fontsize=9, color=BLUE)
        for start, end in edges:
            if name == "architecture.png" and (start, end) in {(2, 4), (5, 6)}:
                points = [(8.35,4.81),(8.35,4.22),(5,4.22),(5,3.69)] if start == 2 else [(8.35,2.71),(8.35,2.15),(1.65,2.15),(1.65,1.59)]
                ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]], color=GREY, lw=1.3)
                ax.annotate("", xy=points[-1], xytext=points[-2], arrowprops={"arrowstyle":"->", "color":GREY, "lw":1.3})
                continue
            x1, y1, _ = nodes[start]; x2, y2, _ = nodes[end]
            dx, dy = x2-x1, y2-y1
            if abs(dy) > abs(dx):
                y1 += .49 if dy > 0 else -.49; y2 -= .49 if dy > 0 else -.49
            else:
                x1 += 1.49 if dx > 0 else -1.49; x2 -= 1.49 if dx > 0 else -1.49
            ax.annotate("", xy=(x2,y2), xytext=(x1,y1), arrowprops={"arrowstyle":"->", "color":GREY, "lw":1.3})
        fig.savefig(FIGURES / name, dpi=180, bbox_inches="tight", facecolor="white"); plt.close(fig)
    draw("architecture.png", [
        (1.65,5.3,"PyTorch loop\nstep / observe_step"), (5,5.3,"Hooks and monitor\nloss, gradient, validity"), (8.35,5.3,"V3 decision path\nand monitoring tier"),
        (1.65,3.2,"Owned checkpoint\nmodel, optimizer, RNG"), (5,3.2,"Restore and replay\noriginal batch order"), (8.35,3.2,"Verified boundary\nand diagnostic evidence"),
        (1.65,1.1,"Run artifacts\nmetrics, status, reports"), (5,1.1,"FastAPI backend\nread / launch / replay"), (8.35,1.1,"React dashboard\ninspect and compare")],
        [(0,1),(1,2),(0,3),(3,4),(2,4),(4,5),(5,6),(6,7),(7,8)], 6.3)
    draw("localization.png", [
        (1.65,4.8,"Observed stop\nat target attempt T"), (5,4.8,"Select strategy\nbinary / sequential / auto"), (8.35,4.8,"Optional binary probes\ncandidate boundary"),
        (8.35,2.8,"Independent replay\ninitial / certified anchor"), (5,2.8,"Check first anomaly\nhealthy step and agreement"), (1.65,2.8,"Sufficient and\nconsistent evidence?"),
        (1.65,.8,"Verified boundary\nor explicit limited status")], [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6)], 5.7)


def charts():
    import csv
    with (DOCS / "results/final/gpu/full/detection.csv").open() as stream:
        rows={r["arm"]:r for r in csv.DictReader(stream) if r["fault"]=="all"}
    fig, axs=plt.subplots(1,2,figsize=(9,3.4))
    labels=["Frozen Day 13", "Balanced"]
    for ax,key,title,denominator in [(axs[0],"tp","Planned fault recall",78),(axs[1],"warned","Healthy runs with warnings",12)]:
        values=[int(rows[a][key])/denominator*100 for a in ["day13","balanced"]]
        ax.bar(labels,values,color=[GREY,TEAL],width=.55); ax.set_ylim(0,110); ax.set_ylabel("Percent of designated cases"); ax.set_title(title,fontweight="bold",color=BLUE)
        for i,v in enumerate(values): ax.text(i,v+3,f"{v:.1f}%",ha="center")
        if key=="warned": ax.axhline(20,color="#a44b3c",linestyle="--",label="20% target"); ax.legend(frameon=False,loc="upper right")
    fig.tight_layout(); fig.savefig(FIGURES/"detection.png",dpi=180); plt.close(fig)
    from statistics import median
    with (DOCS/"results/final/gpu/full/matched.csv").open() as stream: matched=list(csv.DictReader(stream))
    models=["MLP","CNN","ResNet-18","ResNet-50","Transformer"]
    model_ids=["mlp","cnn","resnet18","resnet50","transformer"]
    ratios={key:[median(float(r[key]) for r in matched if r['group']=='timing' and r['model']==model and r['arm']=='balanced') for model in model_ids] for key in ['frozen_speedup','overhead']}
    for name,values,ylabel,target in [
        ("speedup.png",ratios['frozen_speedup'],"Balanced speedup vs frozen Day 13 (x)",1),
        ("overhead.png",ratios['overhead'],"Balanced overhead vs native PyTorch (%)",50)]:
        fig,ax=plt.subplots(figsize=(9,3.8)); ax.bar(models,values,color=TEAL,width=.6)
        ax.set_ylabel(ylabel); ax.set_ylim(0,max(values)*1.2)
        ax.axhline(target,color="#a44b3c",linestyle="--",label="Baseline" if target==1 else "50% target")
        for i,v in enumerate(values): ax.text(i,v+max(values)*.025,f"{v:.2f}x" if name.startswith("speed") else f"{v:.1f}%",ha="center")
        ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIGURES/name,dpi=180); plt.close(fig)


def render():
    TEMP.mkdir(parents=True, exist_ok=True)
    for name,file in [("Report","arial.ttf"),("Report-Bold","arialbd.ttf"),("Report-Italic","ariali.ttf")]:
        pdfmetrics.registerFont(TTFont(name,str(Path("C:/Windows/Fonts")/file)))
    pdfmetrics.registerFontFamily("Report", normal="Report",bold="Report-Bold",italic="Report-Italic",boldItalic="Report-Bold")
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Body",fontName="Report",fontSize=9.5,leading=14,spaceAfter=8,textColor=colors.HexColor(BLUE)))
    styles.add(ParagraphStyle(name="Chapter",fontName="Report-Bold",fontSize=19,leading=24,spaceAfter=18,textColor=colors.HexColor(BLUE)))
    styles.add(ParagraphStyle(name="Sub",fontName="Report-Bold",fontSize=12,leading=17,spaceBefore=10,spaceAfter=8,textColor=colors.HexColor(TEAL)))
    styles.add(ParagraphStyle(name="Cell",fontName="Report",fontSize=7.7,leading=10.4,spaceAfter=0,wordWrap="CJK"))
    styles.add(ParagraphStyle(name="Caption",fontName="Report-Italic",fontSize=8.3,leading=11,spaceAfter=12,textColor=colors.HexColor(GREY)))
    styles.add(ParagraphStyle(name="CoverTitle",fontName="Report-Bold",fontSize=34,leading=42,spaceAfter=20,textColor=colors.HexColor(BLUE)))
    styles.add(ParagraphStyle(name="CoverSub",fontName="Report",fontSize=17,leading=25,spaceAfter=18,textColor=colors.HexColor(TEAL)))
    styles.add(ParagraphStyle(name="CodeBlock",fontName="Courier",fontSize=7.4,leading=10,backColor=colors.HexColor("#f1f4f7"),borderPadding=8,spaceAfter=12))
    def markup(text):
        text=escape(text)
        text=re.sub(r"\[([^\]]+)\]\(([^)]+)\)",lambda m:m[1],text)
        text=re.sub(r"\*\*([^*]+)\*\*",r"<b>\1</b>",text)
        text=re.sub(r"`([^`]+)`",r'<font name="Courier" size="8">\1</font>',text)
        return text
    class ReportDoc(BaseDocTemplate):
        def afterFlowable(self,flowable):
            if isinstance(flowable,Paragraph) and flowable.style.name=="Chapter":
                key="chapter-"+str(self.seq.nextf("chapters"))
                self.canv.bookmarkPage(key); self.canv.addOutlineEntry(flowable.getPlainText(),key,0)
                self.notify("TOCEntry",(0,flowable.getPlainText(),self.page,key))
    output=DOCS/"TrainBisect_Technical_Report.pdf"
    doc=ReportDoc(str(output),pagesize=(595.28,841.89),leftMargin=49,rightMargin=49,topMargin=55,bottomMargin=49,title="TrainBisect 0.3.0 Technical Report",author="Sreedhara Sriraj; Sai Nandan Reddy Garlapati")
    def page(canvas,document):
        if document.page>1:
            canvas.setFont("Report",8); canvas.setFillColor(colors.HexColor(GREY))
            canvas.drawString(49,811,"TRAINBISECT 0.3.0 | TECHNICAL REPORT")
            canvas.setStrokeColor(colors.HexColor("#d7e2e8")); canvas.line(49,802,546,802)
        canvas.setFont("Report",8); canvas.setFillColor(colors.HexColor(GREY)); canvas.drawCentredString(297.6,27,str(document.page))
    doc.addPageTemplates(PageTemplate(id="report",frames=[Frame(49,49,497.28,737.89,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=page))
    story=[Spacer(1,1.2*inch),Paragraph("TrainBisect 0.3.0",styles["CoverTitle"]),Paragraph("Technical project report",styles["CoverSub"]),Paragraph("Neural network training monitoring, deterministic replay and verified fault localization",styles["CoverSub"]),Spacer(1,28),Paragraph("Sreedhara Sriraj<br/>Sai Nandan Reddy Garlapati",styles["Body"]),Paragraph("17 December 2026 | MIT License",styles["Body"]),Spacer(1,22),Paragraph("Evidence-based account of the implemented system, retained CPU and Tesla T4 experiments, and release preparation.",styles["Body"]),Paragraph("Repository: https://github.com/sriraj2531/TrainBisect",styles["Body"]),Paragraph("Benchmark source: eb3110f | Frozen baseline: 4926e31<br/>Release source base: d8bb4c0 (cleanup PR #20)",styles["Body"]),PageBreak(),Paragraph("Contents",styles["CoverSub"])]
    toc=TableOfContents(); toc.levelStyles=[ParagraphStyle(name="TOC",fontName="Report",fontSize=10,leading=20,leftIndent=0,rightIndent=20)]
    story.extend([toc,Spacer(1,20),Paragraph("Evidence note: Historical benchmark results and newly executed release checks are separate. See docs/release_validation.md for the current check record and the GitHub release for final artifact hashes and publication status.",styles["Body"])])
    text=(DOCS/"TrainBisect_Technical_Report.md").read_text(encoding="utf-8")
    lines=text[text.index("# 1. Abstract"):].splitlines(); i=0; equation=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1; continue
        if line.startswith("# "):
            story.extend([PageBreak(),Paragraph(markup(line[2:]),styles["Chapter"])]); i+=1
        elif line.startswith("## "):
            story.append(Paragraph(markup(line[3:]),styles["Sub"])); i+=1
        elif line.startswith("!["):
            match=re.match(r"!\[([^\]]+)\]\(([^)]+)\)",line); img=Image(str(DOCS/match[2]))
            scale=min(497/img.imageWidth,290/img.imageHeight); img.drawWidth=img.imageWidth*scale; img.drawHeight=img.imageHeight*scale
            story.append(KeepTogether([img,Spacer(1,7),Paragraph(markup(match[1]),styles["Caption"])])); i+=1
        elif line.startswith("$$"):
            equation+=1; formula=line.strip("$")
            fig=plt.figure(figsize=(9,.65)); fig.text(.01,.5,"$"+formula+"$",fontsize=13,va="center"); fig.patch.set_alpha(0)
            path=TEMP/f"equation-{equation}.png"; fig.savefig(path,dpi=180,bbox_inches="tight",pad_inches=.08); plt.close(fig)
            img=Image(str(path)); scale=min(490/img.imageWidth,42/img.imageHeight); img.drawWidth=img.imageWidth*scale; img.drawHeight=img.imageHeight*scale
            story.extend([img,Spacer(1,10)]); i+=1
        elif line.startswith("```"):
            code=[]; i+=1
            while i<len(lines) and not lines[i].startswith("```"): code.append(lines[i]); i+=1
            story.append(Preformatted("\n".join(code),styles["CodeBlock"],maxLineLength=91)); i+=1
        elif line.startswith("|"):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith("|"):
                cells=[c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[:\- ]+",c) for c in cells): rows.append(cells)
                i+=1
            count=len(rows[0]); weights=[1]*count
            if count==6: weights=[1.15,.8,.9,.9,1,.95]
            if count==4 and any("Contributor" in x for x in rows[0]): weights=[.8,1.35,1.35,.9]
            widths=[497*w/sum(weights) for w in weights]
            table=Table([[Paragraph(markup(c),styles["Cell"]) for c in row] for row in rows],colWidths=widths,repeatRows=1,hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e1edf2")),("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),("LINEBELOW",(0,0),(-1,0),.7,colors.HexColor(TEAL)),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f6f8fa")])]))
            story.extend([table,Spacer(1,12)])
        else:
            paragraph=[line]; i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].startswith(("#","|","```","![","$$")): paragraph.append(lines[i].strip()); i+=1
            story.append(Paragraph(markup(" ".join(paragraph)),styles["Body"]))
    doc.multiBuild(story)
    print(output)


if __name__=="__main__":
    diagrams(); charts(); render()
