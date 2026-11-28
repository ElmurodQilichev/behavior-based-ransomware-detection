import json, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

D = sys.argv[1]   # dataset directory
OUT = sys.argv[2]  # output directory
tr = pd.read_csv(f"{D}/MLRan_X_train_RFE.csv")
te = pd.read_csv(f"{D}/MLRan_X_test_RFE.csv")
names = json.load(open(f"{D}/RFE_selected_feature_names_dic.json"))
feat = [c for c in tr.columns if c not in ("sample_id", "sample_type", "family_label", "type_label")]
Xtr, ytr, Xte, yte = tr[feat].values, tr.sample_type.values, te[feat].values, te.sample_type.values
ttr, tte = tr.type_label.values, te.type_label.values
TYPE = {1: "locker", 2: "crypto", 3: "raas", 4: "modern"}


def models(seed):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=seed),
        "MLP (2 qatlam)": make_pipeline(StandardScaler(), MLPClassifier((128, 64), max_iter=400,
                                                                          early_stopping=True, random_state=seed)),
    }


def metrics(y, p, s):
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return dict(acc=accuracy_score(y, p), prec=precision_score(y, p), rec=recall_score(y, p),
                f1=f1_score(y, p), auc=roc_auc_score(y, s), fpr=fp / (fp + tn), fnr=fn / (fn + tp),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def score(m, X):
    return m.predict_proba(X)[:, 1]


res = {"n_features": len(feat), "n_train": len(tr), "n_test": len(te),
       "train_pos": int(ytr.sum()), "test_pos": int(yte.sum())}

# ---- Exp 1: main comparison, 5 seeds
SEEDS = [0, 1, 2, 3, 4]
runs = {}
fitted = {}
for seed in SEEDS:
    for n, m in models(seed).items():
        t = time.time(); m.fit(Xtr, ytr); ft = time.time() - t
        t = time.time(); s = score(m, Xte); it = (time.time() - t) / len(Xte) * 1000
        r = metrics(yte, (s >= .5).astype(int), s); r["fit_s"] = ft; r["inf_ms"] = it
        runs.setdefault(n, []).append(r)
        if seed == 0: fitted[n] = m
exp1 = {}
for n, rs in runs.items():
    df = pd.DataFrame(rs)
    exp1[n] = {k: [float(df[k].mean()), float(df[k].std(ddof=0))] for k in
               ["acc", "prec", "rec", "f1", "auc", "fpr", "fnr", "fit_s", "inf_ms"]}
    exp1[n]["cm_seed0"] = {k: rs[0][k] for k in ["tn", "fp", "fn", "tp"]}
res["exp1"] = exp1

# ---- per-type recall (best model by F1 mean)
best = max(exp1, key=lambda k: exp1[k]["f1"][0])
res["best"] = best
s = score(fitted[best], Xte); p = (s >= .5).astype(int)
res["per_type_seed0"] = {TYPE[t]: dict(n=int((tte == t).sum()), recall=float(p[tte == t].mean())) for t in TYPE}
res["per_type_seed0"]["goodware"] = dict(n=int((tte == 0).sum()), specificity=float((1 - p[tte == 0]).mean()))

# ---- Exp 2: leave-one-type-out (unseen ransomware type), RF + GB + LR
exp2 = {}
Xall = np.vstack([Xtr, Xte]); yall = np.concatenate([ytr, yte]); tall = np.concatenate([ttr, tte])
for t, tn in TYPE.items():
    train_mask = tall != t
    # train on all other ransomware types + 80% goodware, test on held-out type + 20% goodware
    rng = np.random.RandomState(42)
    gw = np.where(tall == 0)[0]; rng.shuffle(gw)
    gw_te = set(gw[: int(len(gw) * .2)])
    tr_idx = [i for i in range(len(yall)) if train_mask[i] and not (tall[i] == 0 and i in gw_te)]
    te_idx = [i for i in range(len(yall)) if tall[i] == t or (tall[i] == 0 and i in gw_te)]
    row = {}
    for n in ["Logistic Regression", "Random Forest", "Gradient Boosting", "MLP (2 qatlam)"]:
        m = models(0)[n]; m.fit(Xall[tr_idx], yall[tr_idx])
        sc = score(m, Xall[te_idx]); pr = (sc >= .5).astype(int)
        yy, tt = yall[te_idx], tall[te_idx]
        row[n] = dict(recall_unseen=float(pr[tt == t].mean()), specificity=float((1 - pr[tt == 0]).mean()),
                      n_unseen=int((tt == t).sum()), f1=float(f1_score(yy, pr)))
    exp2[tn] = row
res["exp2"] = exp2

# ---- Exp 3: feature-count ablation using RF importances (computed on train only)
imp = fitted["Random Forest"].feature_importances_
order = np.argsort(-imp)
res["top_features"] = [dict(name=names.get(feat[i], feat[i]), importance=float(imp[i])) for i in order[:15]]
abl = {}
for k in [5, 10, 25, 50, 100, len(feat)]:
    idx = order[:k]
    f1s, aucs, fprs, fnrs, accs = [], [], [], [], []
    for seed in SEEDS:
        m = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed).fit(Xtr[:, idx], ytr)
        s = score(m, Xte[:, idx]); r = metrics(yte, (s >= .5).astype(int), s)
        f1s.append(r["f1"]); aucs.append(r["auc"]); fprs.append(r["fpr"]); fnrs.append(r["fnr"]); accs.append(r["acc"])
    abl[str(k)] = dict(f1=float(np.mean(f1s)), f1_sd=float(np.std(f1s)), acc=float(np.mean(accs)), auc=float(np.mean(aucs)),
                       fpr=float(np.mean(fprs)), fnr=float(np.mean(fnrs)))
res["exp3"] = abl

# feature groups by prefix
grp = {}
for i in order:
    nm = names.get(feat[i], feat[i]); g = nm.split(":")[0] if ":" in nm else "other"
    grp.setdefault(g, [0, 0.0]); grp[g][0] += 1; grp[g][1] += float(imp[i])
res["groups"] = {g: dict(count=c, importance=v) for g, (c, v) in sorted(grp.items(), key=lambda x: -x[1][1])}

json.dump(res, open(f"{OUT}/results.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False)[:6000])
