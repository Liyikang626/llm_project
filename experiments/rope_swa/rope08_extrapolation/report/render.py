"""Redraw plots from audited compact scores. Raw string-scoring audit is recorded in provenance.json."""
from pathlib import Path
import csv
import json
import math
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P=Path(__file__).resolve().parent
LABEL={"RoPE":"原始 RoPE · 36618","ALiBi":"固定 ALiBi · 193908","YaRN":"RoPE + YaRN · 36618"}
COLOR={"RoPE":"#53667d","ALiBi":"#007f82","YaRN":"#c46a24"}
MARKER={"RoPE":"o","ALiBi":"D","YaRN":"s"}
LENGTHS=(2048,4096,8192,16384,32768,65536)
TASKS=("niah_single_1","niah_multikey_2")
FILES=("RoPE","ALiBi","YaRN")
D={k:[] for k in FILES}
with (P/"sample_scores.csv").open(encoding="utf-8",newline="") as stream:
    for row in csv.DictReader(stream):
        for key in ("length","index","input_tokens"):row[key]=int(row[key])
        for key in ("score","depth"):row[key]=float(row[key])
        D[row["model"]].append(row)
R={k:{(r["length"],r["task"],r["index"]):r for r in rows} for k,rows in D.items()}
assert all(len(rows)==len(R[k])==384 for k,rows in D.items())
for key,a in R["RoPE"].items():
    for kind in FILES:
        b=R[kind][key]
        assert a["prompt_sha256"]==b["prompt_sha256"] and a["input_tokens"]==b["input_tokens"]

def subset(kind,task,length):
    rows=[R[kind][length,task,i] for i in range(32)]
    assert len(rows)==32
    return rows

scores={kind:{task:[np.mean([r["score"] for r in subset(kind,task,n)]) for n in LENGTHS]
              for task in TASKS} for kind in FILES}
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":11,
    "axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,
    "text.color":"#193348","axes.labelcolor":"#29465c",
    "xtick.color":"#425a6b","ytick.color":"#425a6b"})

def layout(ax,title):
    ax.set_title(title,loc="left",weight="bold",fontsize=13,pad=13)
    ax.set_xticks(range(6),["2K","4K","8K","16K","32K","64K"])
    ax.set_xlim(-.2,5.25)
    ax.set_xlabel("RULER 长度档（包含至多 128 个生成 tokens）")
    ax.axvspan(3.5,5.25,color="#e9eef3",alpha=.65,zorder=-1)
    ax.grid(axis="y",alpha=.23)
    ax.set_axisbelow(True)

fig,axs=plt.subplots(1,2,figsize=(13.6,5.8))
fig.subplots_adjust(left=.065,right=.98,top=.75,bottom=.19,wspace=.20)
fig.text(.06,.925,"0.8B 长文检索 · RoPE、固定 ALiBi 与 YaRN",fontsize=21,weight="bold")
fig.text(.06,.855,"两项作业均完成   /   每个任务、每个长度 32 例   /   三组共用 384 个 prompt   /   阴影为超过 16K 训练长度",fontsize=11,color="#536b7d")
for ax,task,title in zip(axs,TASKS,["01   单目标检索 · 重复无关文本干扰","02   目标键值检索 · 大量相似键值对干扰"]):
    layout(ax,title)
    for i,kind in enumerate(FILES):
        ax.plot(range(6),scores[kind][task],color=COLOR[kind],marker=MARKER[kind],
                ms=7-i,markerfacecolor="white",lw=2,label=LABEL[kind],zorder=3+i)
    ax.set(ylim=(0,108),yticks=[0,25,50,75,100],ylabel="官方检索得分（%）")
axs[0].text(.35,58,"三组全部 32/32\n这项任务已饱和，无法区分架构",fontsize=13,color="#536b7d")
axs[0].legend(loc="lower left",frameon=False,fontsize=10)
for kind,offset in [("RoPE",-3),("ALiBi",4),("YaRN",-1)]:
    y=scores[kind][TASKS[1]][-1]
    axs[1].annotate(f"{int(y*32/100)}/32  ·  {y:.2f}%",xy=(5,y),xytext=(3.75,y+offset),
                    color=COLOR[kind],fontsize=10,arrowprops=dict(arrowstyle="-",color=COLOR[kind],lw=.8))
fig.text(.06,.065,"本轮为 RULER v1 两任务诊断。ALiBi 模型 seed42，原始 RoPE / YaRN 同用 seed1234 的 checkpoint36618。",fontsize=10,color="#536b7d")
fig.savefig(P/"ruler_comparison.png",dpi=170,facecolor="white")
plt.close(fig)

task=TASKS[1]
depths=np.array([R["RoPE"][65536,task,i]["depth"] for i in range(32)])
groups=np.minimum((depths*4).astype(int),3)
heat=np.zeros((3,4));annotations=[]
for j,kind in enumerate(FILES):
    row=[]
    for b in range(4):
        successes=sum(R[kind][65536,task,i]["score"]==100 for i in range(32) if groups[i]==b)
        n=int(sum(groups==b))
        heat[j,b]=successes/n*100
        row.append(f"{successes}/{n}\n{heat[j,b]:.1f}%")
    annotations.append(row)

fig,axs=plt.subplots(1,2,figsize=(13.6,5.5),gridspec_kw={"width_ratios":[1,.95]})
fig.subplots_adjust(left=.11,right=.975,top=.74,bottom=.20,wspace=.34)
fig.text(.06,.925,"64K 的差异来自哪里？",fontsize=21,weight="bold")
fig.text(.06,.85,"仅分析相似键值对干扰任务   /   位置按正确答案在输入中的 token 深度分组   /   每个格子标注答对数和样本数",fontsize=11,color="#536b7d")
im=axs[0].imshow(heat,cmap="YlGnBu",vmin=0,vmax=100,aspect="auto")
axs[0].set_xticks(range(4),["前 0–25%","25–50%","50–75%","后 75–100%"])
axs[0].set_yticks(range(3),["原始 RoPE","固定 ALiBi","RoPE + YaRN"])
axs[0].set_title("答案位置分布 · 64K",loc="left",weight="bold",pad=15)
axs[0].tick_params(length=0,pad=8,labelsize=10)
for j in range(3):
    for b in range(4):
        axs[0].text(b,j,annotations[j][b],ha="center",va="center",fontsize=12,
                    color="white" if heat[j,b]>55 else "#193348")
layout(axs[1],"相对原始 RoPE 的得分差")
for kind in ["ALiBi","YaRN"]:
    diff=np.array(scores[kind][task])-scores["RoPE"][task]
    axs[1].plot(range(6),diff,color=COLOR[kind],marker=MARKER[kind],lw=2,label=LABEL[kind])
axs[1].axhline(0,color="#53667d",ls="--",lw=1)
axs[1].set_ylabel("得分差（百分点）")
axs[1].set_ylim(-22,29)
axs[1].legend(frameon=False,loc="lower right",fontsize=10)
fig.text(.06,.065,"每档仅 32 例，每例为 3.125 个百分点。64K 前四分之一的 11 例，三组均未答对。ALiBi 与 YaRN 总分差仅 2 例。",fontsize=10,color="#536b7d")
fig.savefig(P/"ruler_depth.png",dpi=170,facecolor="white")
plt.close(fig)

with (P/"scores.csv").open("w",newline="",encoding="utf-8") as stream:
    out=csv.writer(stream)
    out.writerow(["length","task","n","RoPE","ALiBi","YaRN","ALiBi_minus_RoPE_pp","YaRN_minus_RoPE_pp"])
    for task in TASKS:
        for i,n in enumerate(LENGTHS):
            a,b,c=[scores[k][task][i] for k in FILES]
            out.writerow([n,task,32,a,b,c,b-a,c-a])

rng=np.random.default_rng(42)
paired={}
for length in LENGTHS:
    for kind in ("ALiBi","YaRN"):
        a=np.array([R["RoPE"][length,TASKS[1],i]["score"]/100 for i in range(32)])
        b=np.array([R[kind][length,TASKS[1],i]["score"]/100 for i in range(32)])
        plus=int(((b==1)&(a==0)).sum())
        minus=int(((a==1)&(b==0)).sum())
        idx=rng.integers(0,32,size=(50000,32))
        ci=np.quantile((b-a)[idx].mean(1)*100,[.025,.975])
        n=plus+minus
        prob=min(1,2*sum(math.comb(n,j) for j in range(min(plus,minus)+1))/2**n) if n else 1
        paired[f"{kind}/{length}"]=dict(new_correct=plus,new_incorrect=minus,
            mean_delta_pp=float((b-a).mean()*100),paired_bootstrap95_pp=ci.tolist(),
            mcnemar_exact_unadjusted_p=prob)
summary=dict(samples_per_model=384,total_predictions=1152,prompts_identical=True,
    official_scores_recomputed=True,first_number_scores_identical_for_multikey=True,
    simple_task_format_exception="Baseline 64K index25 repeats trailing digits after correct seven-digit prefix; official substring scores correct",
    scores=scores,paired=paired,
    wall_seconds={"194393":1408,"194394":544},GPU_hours_current_jobs=1952/3600,
    GPU_hours_including_prior_failed_checks=(1952+303)/3600,
    limitations=["two of thirteen RULER tasks","32 cases per task and length",
                 "ALiBi seed42 versus baseline seed1234",
                 "YaRN static4x, no long-context finetuning",
                 "position bin counts are small; unadjusted tests are exploratory"])
(P/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
ordered=sorted(paired,key=lambda k:paired[k]["mcnemar_exact_unadjusted_p"])
previous=0.
for i,key in enumerate(ordered):
    value=min(1.,max(previous,(len(ordered)-i)*paired[key]["mcnemar_exact_unadjusted_p"]))
    paired[key]["holm12_adjusted_p"]=value
    previous=value
(P/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
with (P/"paired_statistics.csv").open("w",newline="",encoding="utf-8") as stream:
    writer=csv.writer(stream)
    writer.writerow(["comparison","delta_pp","new_correct","new_incorrect","bootstrap_low_pp","bootstrap_high_pp","mcnemar_exact_p","holm12_p"])
    for key,value in paired.items():
        writer.writerow([key,value["mean_delta_pp"],value["new_correct"],value["new_incorrect"],
                         *value["paired_bootstrap95_pp"],value["mcnemar_exact_unadjusted_p"],value["holm12_adjusted_p"]])
print("PASS compact-data pairing, plots, score table and paired statistical tables")