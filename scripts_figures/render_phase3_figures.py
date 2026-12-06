"""Render the six publication figures and test the same scene at both publication resolutions."""
import argparse
import json
from pathlib import Path

from figure_layout import Page, table, one, WIDTH, FONT, PUB, pdf_bytes, rgb_image, plt, np
from figure_geometry import check_renderer, pairs, Bbox
import pymupdf as pdf
from hashlib import sha256

ARMS = ["Base_Gen0","Arm_H_Human","Arm_M_MetaRater","Arm_S1_RawSynthetic",
        "Arm_R1_CuratedSynthetic","Arm_S2_RecursiveUncurated","Arm_R2_RecursiveCurated"]


def point(row, field, lower=None, upper=None, scale=1):
    return tuple(float(row[k])*scale if k else None for k in (field,lower,upper))


def panel(c, col, y, labels, xlabel, series, limits, ticks, h=111, left=66):
    x=left+col*222
    ax=c.ax(x,y,211-left,h)
    ax.set(xlim=limits, xticks=ticks, xlabel=xlabel, ylim=(len(labels)-.40,-.60),
           yticks=range(len(labels)),yticklabels=labels)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    if limits[0]<0<limits[1]:
        ax.axvline(0,color="#B8BDC0",ls=":",lw=.65)
    for i,values in enumerate(zip(*series, strict=True)):
        if c.style=="A" and len(values)==2:
            ax.plot([v[0] for v in values],[i,i],color="#A1A6AA",lw=1.25)
        for j,(v,lo,hi) in enumerate(values):
            color=c.colors[j if len(values)>1 else col]
            cy=i if len(values)==1 or c.style=="A" else i+(j-.5)*.29
            if c.style=="C":
                ax.barh(cy,v,height=.17 if len(values)>1 else .36,color=color,alpha=.58,lw=0)
            elif c.style=="B":
                ax.hlines(cy,0,v,color=color,lw=1.05)
            if lo is not None:
                ax.errorbar(v,cy,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt="none",ecolor=color,
                            capsize=2.2 if c.style=="C" else 0,capthick=1.15,elinewidth=2.2 if c.style=="C" else 1.1,zorder=3)
            if c.style!="C" or lo is None:
                ax.plot(v,cy,marker="o" if j==0 else "D",ms=4.4,mec=color,
                        mfc="white" if j==0 and c.style=="A" else color,zorder=4)
    return ax


def header(c,n,title,detail,keys=()):
    y=15+n*230
    c.header(y,"ab"[n],title,detail)
    for j,key in enumerate(keys):
        c.text(33+j*162,y+36,key,weight="bold",color=c.colors[j])
    return y+56


def calibration(c):
    s=table("S1")
    y=header(c,0,"Paired reading responses","Elementary minus advanced; higher minus lower measured rhythm alternation.",
             ["Observed","Held-out prediction"])
    for col,(metric,pred,unit,scale,lim,ticks) in enumerate([
        ("gaze_ms_word","wmbe_v1_gaze_duration_load","Gaze (ms per word)",1,(-5.8,2.4),[-5,-2.5,0,2]),
        ("regressions","wmbe_v1_regression_risk","Regressions (pp)",100,(-.04,.85),[0,.4,.8])]):
        series=[[point(one(s,measure=m,contrast=t),"change","low","high",scale) for t in
                ("elementary minus advanced","higher minus lower alternation")] for m in (metric,pred)]
        panel(c,col,y,["Version","Rhythm"],unit,series,lim,ticks)
    y=header(c,1,"Held-out prediction","GroupKFold holds complete articles together; intervals resample articles.")
    for col,(metric,title,lim,ticks) in enumerate([("pearson","Head correlation",(-.03,.27),[0,.1,.2]),
                                                 ("delta_r2","Added R²",(-.04,.045),[-.04,0,.04])]):
        rows=[one(s,model="head" if col==0 else "plus_head",comparison="surfaces",outcome=o) for o in
              ("regressions","gaze_ms_word","reading_ms_word")]
        panel(c,col,y,["Regression","Gaze","Total time"],title,[[point(r,metric,*((None,None) if col==0 else ("delta_lo","delta_hi"))) for r in rows]],lim,ticks)


def benchmark(c):
    f=table("1")
    y=header(c,0,"Peer review","Same-paper comparisons use presentation or clarity ratings.",["Abstract","Full paper"])
    for col,(metric,axis,limits,ticks) in enumerate([("pearson","Pearson correlation",(-.06,.16),[-.05,0,.1]),
                                                    ("delta_r2","Added R²",(-.065,.025),[-.06,-.03,0])]):
        series=[[point(one(f,dataset=d,outcome="clarity",model=scale+" v1"),metric,
                       "low" if col else None,"high" if col else None) for d in ("ICLR 2024","PeerRead","ICLR matched coverage")] for scale in ("abstract","full")]
        panel(c,col,y,["ICLR","PeerRead","Matched"],axis,series,limits,ticks)
    y=header(c,1,"Executable revision","Left: fixture submissions. Right: matched human and editor revisions.")
    t=table("2")
    for col,(labels,sets) in enumerate([(["Oracle","Chopper","Stripper","Dropper"],[("Harbor",s) for s in
                       ("oracle","chopper_bot","buzzword_stripper_bot","fact_dropper_bot")]),
                  (["Beemo edit","Beemo human","IteraTeR edit","IteraTeR human"],[("Beemo","sciedit_arm3_edits"),("Beemo","human_edits"),
                    ("IteraTeR","sciedit_arm3_edits"),("IteraTeR","after")])]):
        panel(c,col,y,labels,"All gates passed (%)",[[point(one(t,dataset=d,system=s),"pass_rate",scale=100) for d,s in sets]],
              (-2,107) if col==0 else (-1,45),[0,50,100] if col==0 else [0,20,40],left=71)


def corpus(c):
    s=table("S5")
    y=header(c,0,"Textbook structure","Human STEM manuscripts and synthetic textbook passages.",["Human","Cosmopedia"])
    for col,(labels,metrics) in enumerate([(["Clarity","Grounding"],["wmbe_v1_clarity_score","dag_sink_grounding"]),
                                          (["Unbridged","Surprise"],["unbridged_transition_rate","macro_retrieval_surprise"])]):
        rows=[one(s,contrast_id="H1_Cosmopedia_Textbook_vs_STEM_Human",metric=m) for m in metrics]
        panel(c,col,y,labels,"Mean score or rate",[[point(r,k) for r in rows] for k in ("mean_ctrl","mean_treat")],(-.025,1.04),[0,.5,1])
    y=header(c,1,"Terminal credit assignment","Passage means with percentile bootstrap intervals.")
    g=table("S6")
    for col,(metric,label,lim,ticks) in enumerate([("l3_to_l1_grad_ratio","Upper QK / lower MLP",(0,.46),[0,.2,.4]),
                                             ("long_range_nll_gain","Context gain (nats/token)",(0,.86),[0,.4,.8])]):
        panel(c,col,y,["Human","Meta-rater","Synthetic","Curated"],label,[[point(one(g,arm=a,metric=metric),"mean","ci_low","ci_high") for a in ARMS[1:5]]],lim,ticks)


def recursion(c):
    t=table("3")
    for n,(title,desc,plots) in enumerate([
        ("Local prediction","Local loss and forced-choice accuracy on held-out human text.",[
        ("short_64tok_nll","Short NLL (nats/token)",1,(0,3.1),[0,1.5,3]),("local_cloze_acc","Local cloze (%)",100,(0,100),[0,50,100])]),
        ("Long-range synthesis","Longer context predicts the closing sentence; attention measures entity retrieval.",[
        ("long_range_synthesis_gain","Context gain (nats/token)",1,(0,.47),[0,.2,.4]),
        ("l3_entity_lookback_ratio","L3 entity lookback (%)",100,(0,34),[0,15,30])])]):
        y=header(c,n,title,desc,["First generation","Second generation"])
        for col,(metric,unit,scale,lim,ticks) in enumerate(plots):
            series=[[point(one(t,group=a,metric=metric),"estimate","low","high",scale) for a in arms] for arms in (ARMS[3:5],ARMS[5:])]
            panel(c,col,y,["Raw","Curated"],unit,series,lim,ticks)


def cohorts(c):
    f=table("S4")
    labels=["STEM human","Raw arXiv","Raw books","Raw web","Wiki / arXiv","Rated arXiv","Rated books","Rated web","Stanford",
            "OpenStax","Web samples","TinyStories","Edu 3 · late","Edu 3 · early","Edu 4 · late","Edu 4 · early","Edu 5 · late","Edu 5 · early"]
    assert len(labels)==len(f)
    for n,title in enumerate(["Human and filtered","Synthetic and web"]):
        y=15+n*266
        c.header(y,"ab"[n],title,"Late denotes the 2025 crawl; early denotes crawls before 2023." if n else "Cohorts in source order; Stanford is a synthetic textbook collection.")
        sub=f.iloc[n*9:(n+1)*9]
        for col,(k,lab) in enumerate([("wmbe_v1_clarity_score_mean","Mean clarity"),("dag_sink_grounding_mean","Grounded fraction")]):
            estimates=[]
            for _,r in sub.iterrows():
                se=r[k.removesuffix("_mean")+"_sd"]/np.sqrt(r.n_docs)
                estimates.append((r[k],r[k]-se,r[k]+se))
            panel(c,col,y+42,labels[n*9:(n+1)*9],lab,[estimates],(-.03,1.04),[0,.5,1],h=170,left=69)


def trajectories(c):
    t=table("S7")
    colors=[c.colors[0],c.colors[1],"#565656"]
    seeds=sorted(set(t.loc[t.arm!=ARMS[0],"seed"]))
    for n,(title,plots) in enumerate([("Checkpoint trajectories",[("long_range_synthesis_gain","Synthesis (nats/token)",1),("l3_entity_lookback_ratio","Lookback (%)",100)]),
            ("Attention destinations",[("l3_root_entity_mass","Root mass (%)",100),("l3_generic_sink_mass","Sink mass (%)",100)])]):
        y=15+n*230
        if n:
            y=header(c,n,title,"Bars show seed means; whiskers span the observed lineage range.",["First generation","Second generation"])
            for j,(metric,label,scale) in enumerate(plots):
                series=[]
                for generation in (ARMS[3:5],ARMS[5:7]):
                    group=[]
                    for arm_id in generation:
                        vals=t.loc[t.arm==arm_id,metric]*scale
                        group.append((vals.mean(),vals.min(),vals.max()))
                    series.append(group)
                lim,ticks=((0,2.1),[0,1,2]) if j==0 else ((0,46),[0,20,40])
                panel(c,j,y,["Raw","Curated"],label,series,lim,ticks)
            continue
        c.header(y,"ab"[n],title,"Lines connect each parent to its descendant; B denotes the shared base.")
        for j,s in enumerate(seeds):
            c.text(35+j*124,y+35,f"Seed {s}",color=colors[j],weight="bold")
        for j,(metric,label,scale) in enumerate(plots):
            ax=c.ax(47+j*220,y+56,157,110)
            # Adjacent R and S pairs denote separately generated training corpora.
            order=[0,1,2,3,5,4,6]
            for k,seed in enumerate(seeds):
                vals=[float(one(t,arm=ARMS[a],seed=0 if a==0 else seed)[metric])*scale for a in order]
                pos=np.arange(len(vals))+(k-1)*.065
                ax.plot(pos[1:],vals[1:],ls="none",marker=["o","D","^"][k],ms=3.5,color=colors[k])
                for section in (slice(3,5),slice(5,7)):
                    ax.plot(pos[section],vals[section],color=colors[k],lw=.9)
            ax.plot(0,vals[0],"ko",ms=4)
            ax.set(xticks=range(7),xticklabels=["B","H","M","S1","S2","R1","R2"],xlim=(-.5,6.5),xlabel=label)
            ax.margins(y=.2)
            low,high=ax.get_ylim()
            ax.set_yticks([tick for tick in ax.get_yticks() if low<=tick<=high])


BUILDERS=dict(Fig1=calibration,Fig2=benchmark,Fig3=corpus,Fig4=recursion,FigS1=cohorts,FigS2=trajectories)


def render(name,style,stem):
    c=Page(name,style)
    try:
        BUILDERS[name](c)
        path=stem.with_suffix(".pdf")
        path.write_bytes(pdf_bytes(c.fig))
        png=stem.with_suffix(".png")
        rgb_image(c.fig).save(png,dpi=(600,600))
        checks=[check_renderer(c.fig,name,style,dpi) for dpi in (144,600)]
    finally:
        plt.close(c.fig)
    with pdf.open(path) as doc:
        pg=doc[0]
        assert abs(pg.rect.width-WIDTH)<.0001 and pg.rect.height<=580
        assert not pg.get_image_info() and not pg.get_images() and pg.get_drawings()
        assert all(FONT.replace(" ", "") in f[3] and f[1]=="ttf" and doc.extract_font(f[0])[3] for f in pg.get_fonts())
        spans=[s for b in pg.get_text("dict")["blocks"] for line in b.get("lines",[]) for s in line["spans"] if s["text"].strip()]
        assert min(s["size"] for s in spans)>=8.5
        hits=pairs([(s["text"],Bbox.from_extents(*s["bbox"])) for s in spans])
        assert not hits,hits
        return dict(style=style,width_pt=pg.rect.width,height_pt=pg.rect.height,minimum_font_pt=min(s["size"] for s in spans),
                    fonts=[f[3] for f in pg.get_fonts()],raster_images=0,pdf_text_intersections=len(hits),geometry=checks,
                    pdf_sha256=sha256(path.read_bytes()).hexdigest(),png_sha256=sha256(png.read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PUB / "reproduced/figures")
    out = parser.parse_args().output_dir
    if out.resolve() == PUB / "figures":
        parser.error("Choose a separate output directory for rendered figures")
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for name in BUILDERS:
        records[name] = render(name, "C", out / name)
        print(name, flush=True)
    (out / "figure_checks_phase3.json").write_text(
        json.dumps({"figures": records}, indent=2) + "\n", encoding="utf-8"
    )


if __name__=="__main__":
    main()

