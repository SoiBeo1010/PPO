"""Fixed-validation comparison, paired by weekly scenario identifier."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

def load_groups(path, checkpoint=False):
    groups=defaultdict(dict)
    with path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            u=float(row["U"])
            key=int(row["update"]) if checkpoint else 0
            sid=row["scenario_id"]
            if not math.isfinite(u) or sid in groups[key]:
                raise ValueError(f"Invalid or duplicate U: {path}, {key}, {sid}")
            groups[key][sid]=u
    return groups

def generate(base_path, episodes, output, other=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base=load_groups(base_path)[0]
    if len(base)!=160: raise ValueError("Expected 160 OpenHeu validation weeks")
    avg=statistics.mean(base.values())
    if avg<=0:raise ValueError("OpenHeu U must be positive")
    groups=load_groups(episodes,True)
    paired=load_groups(other,True) if other else None
    result=[]
    for update, values in sorted(groups.items()):
        if values.keys()!=base.keys():raise ValueError(f"Week IDs differ at update {update}")
        p=statistics.mean(values.values())
        row=dict(update=update,weeks=len(base),U_OpenHeu=avg,U_PPO=p,improvement_pct=100*(avg-p)/avg)
        if paired is not None:
            if update not in paired or paired[update].keys()!=base.keys():raise ValueError("Unpaired GP run")
            with_gp=statistics.mean(paired[update].values())
            row.update(U_with_GP=with_gp,U_without_GP=p,GP_gain_minutes=p-with_gp)
        result.append(row)
    if not result:raise ValueError("No completed validation")
    output.mkdir(parents=True,exist_ok=True)
    with (output/"improvement.csv.tmp").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
    (output/"improvement.csv.tmp").replace(output/"improvement.csv")
    fig,ax=plt.subplots(figsize=(7,4))
    ax.axhline(0,color="grey",linewidth=1)
    ax.plot([r["update"] for r in result],[r["improvement_pct"] for r in result],"o-")
    ax.set(xlabel="PPO update",ylabel="U reduction vs OpenHeu (%)",title="Fixed validation bank (160 paired weeks)")
    fig.tight_layout();fig.savefig(output/"improvement.tmp.png");plt.close(fig)
    (output/"improvement.tmp.png").replace(output/"improvement.png")

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job",required=True)
    cli.add_argument("--open",type=Path,default=Path("results/plan_v4/open_val.csv"))
    cli.add_argument("--with-gp",help="Matched GP-on job for the no-GP comparison")
    a=cli.parse_args()
    root=Path("results/plan_v4")
    generate(a.open,root/a.job/"log/val_episodes.csv",root/a.job/"report",
             root/a.with_gp/"log/val_episodes.csv" if a.with_gp else None)
