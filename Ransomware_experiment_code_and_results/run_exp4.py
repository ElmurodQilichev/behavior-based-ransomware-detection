import json, re, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, recall_score, roc_auc_score, confusion_matrix
D, OUT = sys.argv[1], sys.argv[2]
tr = pd.read_csv(f"{D}/MLRan_X_train_RFE.csv"); te = pd.read_csv(f"{D}/MLRan_X_test_RFE.csv")
names = json.load(open(f"{D}/RFE_selected_feature_names_dic.json"))
feat = [c for c in tr.columns if c not in ("sample_id","sample_type","family_label","type_label")]
pat = re.compile(r"CTF|uxtheme|dwmapi|comctl32|ole32|Keyboard Layout|this program cannot|xmllite|\\.manifest|gdi32|user32|imm32|msctf", re.I)
ui = [c for c in feat if pat.search(names.get(c, c))]
keep = [c for c in feat if c not in ui]
print("UI-related removed:", len(ui), "kept:", len(keep))
res = {"removed": len(ui), "kept": len(keep)}
ytr, yte = tr.sample_type.values, te.sample_type.values
def mk(seed):
    return {"Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed)),
            "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
            "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
            "Gradient Boosting": HistGradientBoostingClassifier(random_state=seed)}
for tag, cols in [("all", feat), ("no_ui", keep)]:
    res[tag] = {}
    for n, m in mk(0).items():
        m.fit(tr[cols].values, ytr); s = m.predict_proba(te[cols].values)[:,1]; p = (s>=.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, p).ravel()
        res[tag][n] = dict(acc=accuracy_score(yte,p), f1=f1_score(yte,p), auc=roc_auc_score(yte,s), fpr=fp/(fp+tn), fnr=fn/(fn+tp))
        print(tag, n, {k: round(v,4) for k,v in res[tag][n].items()})
json.dump(res, open(f"{OUT}/results_exp4.json","w"), indent=1)
