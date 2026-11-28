import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open("out/results.json"))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
C = ["#1f4e79","#c0504d","#2e8b57","#d98c1f","#6a5acd"]
# Fig 1: ablation
ks = list(r["exp3"].keys()); lab = [k if k!="483" else "483\n(all)" for k in ks]
f1 = [r["exp3"][k]["f1"] for k in ks]; auc = [r["exp3"][k]["auc"] for k in ks]
fig, ax = plt.subplots(figsize=(6.2,3.4))
ax.plot(range(len(ks)), f1, "-o", color=C[0], label="F1-score")
ax.plot(range(len(ks)), auc, "-s", color=C[1], label="ROC AUC")
for i,(a,b) in enumerate(zip(f1,auc)):
    ax.annotate(f"{a:.3f}", (i,a), textcoords="offset points", xytext=(0,-13), ha="center", fontsize=8, color=C[0])
ax.set_xticks(range(len(ks))); ax.set_xticklabels(lab); ax.set_xlabel("Number of top-ranked features (Random Forest importance)")
ax.set_ylabel("Score"); ax.set_ylim(0.78,1.01); ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig("out/fig_ablation.png", dpi=220); plt.close(fig)
# Fig 2: unseen type
types = ["locker","crypto","raas","modern"]; models = ["Logistic Regression","Random Forest","Gradient Boosting","MLP (2 qatlam)"]
names = {"MLP (2 qatlam)":"MLP (2 layers)"}
fig, ax = plt.subplots(figsize=(6.2,3.4)); w=.2
for j,m in enumerate(models):
    vals=[r["exp2"][t][m]["recall_unseen"] for t in types]
    ax.bar([i+(j-1.5)*w for i in range(4)], vals, w, label=names.get(m,m), color=C[j])
ax.set_xticks(range(4)); ax.set_xticklabels([f"{t}\n(n={r['exp2'][t]['Random Forest']['n_unseen']})" for t in types])
ax.set_ylim(0.85,1.045); ax.set_ylabel("Recall on the unseen ransomware type"); ax.grid(axis="y", alpha=.25)
ax.set_yticks([.85,.90,.95,1.0]); ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper center"); fig.tight_layout(); fig.savefig("out/fig_loto.png", dpi=220); plt.close(fig)
# Fig 3: feature groups
g = r["groups"]; ks2=list(g.keys()); v=[g[k]["importance"]*100 for k in ks2]
fig, ax = plt.subplots(figsize=(6.2,3.0))
ax.barh(ks2[::-1], v[::-1], color=C[0])
for i,(k,x) in enumerate(zip(ks2[::-1], v[::-1])): ax.text(x+.5, i, f"{x:.1f}% ({g[k]['count']} features)", va="center", fontsize=8)
ax.set_xlabel("Share of total Random Forest importance (%)"); ax.set_xlim(0,48); fig.tight_layout(); fig.savefig("out/fig_groups.png", dpi=220); plt.close(fig)
print("ok")
