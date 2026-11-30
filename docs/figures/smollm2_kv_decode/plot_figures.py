"""Rebuild the two figures from the SmolLM2 result directory supplied as argv[1]."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

src = Path(sys.argv[1])
out = Path(__file__).resolve().parent
def read(name):
    return json.loads((src / name).read_text())
summary = read("summary.json")
blue, gray, orange = "#216991", "#a7b7c1", "#b95722"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":9,
    "axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
    "axes.linewidth":0.7,"xtick.major.width":0.7,"ytick.major.width":0.7,
    "svg.fonttype":"none","pdf.fonttype":42,"axes.axisbelow":True})
def save(fig,name):
    for ext in ("png","svg","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=320,facecolor="white")
    plt.close(fig)
def panel(ax,label,title):
    ax.set_title(label+"   "+title,loc="left",pad=10)
    ax.grid(axis="y",color="#e5e9eb",linewidth=0.65)
    ax.tick_params(axis="x",length=0,pad=5)

arch = summary["k_proj"]["matched_architecture"]
assert arch == summary["v_proj"]["matched_architecture"]
m = summary["k_proj"]["mapper"]
for p in ("k_proj","v_proj"):
    catalogue = read(p+"_mapper.json")
    assert catalogue["adapted_compact"] == catalogue["selected"] == catalogue["candidates"][0]["sha"]
    for role in ("fixed","selected"):
        for metric in ("rtl","input","kernel"):
            assert m[role][metric] == summary[p]["mapper"][role][metric]
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,2.85))
fig.subplots_adjust(left=.105,right=.98,bottom=.19,top=.81,wspace=.44)
panel(a,"a","Architecture · Python model")
vals=[arch[k]["cycles"] for k in ("central","nmc")]
a.bar([0,1],vals,width=.56,color=[gray,blue])
for i,v in enumerate(vals): a.text(i,v+200,f"{v:,}",ha="center",va="bottom")
a.set(xticks=[0,1],xticklabels=["Centralized\n4 gateways","Near-memory"],ylim=(0,11600),xlim=(-.62,1.62),ylabel="Cycles per projection")
a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
panel(b,"b","Mapping · 64-tile RTL")
for i,role in enumerate(("fixed","selected")):
    r=m[role]
    assert r["input"]+r["kernel"]==r["rtl"]
    b.bar(i,r["input"],width=.56,color=gray,label="Input" if i==0 else None)
    b.bar(i,r["kernel"],bottom=r["input"],width=.56,color=blue,label="Kernel to done" if i==0 else None)
    b.text(i,r["input"]/2,f'{r["input"]:,}',va="center",ha="center")
    b.text(i,r["input"]+r["kernel"]/2,f'{r["kernel"]:,}',va="center",ha="center",color="white")
    b.text(i,r["rtl"]+55,f'{r["rtl"]:,}',va="bottom",ha="center")
b.set(xticks=[0,1],xticklabels=["Fixed 4 × 8","Selected 1 × 32"],ylim=(0,3180),xlim=(-.62,1.62),ylabel="Cycles per projection")
b.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
b.legend(loc="upper right",bbox_to_anchor=(1.04,1.015),frameon=False,fontsize=6.7,handlelength=1)
save(fig,"architecture_mapping")
fig,axes=plt.subplots(1,3,figsize=(7.2,2.68),sharey=True,sharex=True)
fig.subplots_adjust(left=.095,right=.985,bottom=.23,top=.77,wspace=.15)
records=read("decode.json")
assert len(records)==3
for ax,row,letter,title in zip(axes,records,"abc",("Capital question","Translation","Local processing")):
    steps=row["matched_prefix_steps"]
    for name,style,color,mark in (("k_proj","-",blue,"o"),("v_proj","--",orange,"s")):
        y=[100*t["relative_l2"] for t in row["trace"] if t["name"]==name]
        assert len(y)==len(steps)
        ax.plot(range(1,len(y)+1),y,style,color=color,marker=mark,ms=2.2,lw=1.05,label=name[0].upper())
    panel(ax,letter,title)
    matched=sum(x["top1_match"] for x in steps)
    ax.text(.04,.94,f"Token match  {matched}/{len(steps)}",transform=ax.transAxes,va="top",fontsize=7)
    ax.set(xticks=[1,8,16,24],yticks=[0,2,4,6,8],xlim=(.25,24.75),ylim=(0,10))
axes[0].set_ylabel("Relative L2 error (%)")
fig.supxlabel("Incremental decode step",y=.045,fontsize=8)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.985,1),frameon=False,ncol=2)
save(fig,"incremental_decode")
