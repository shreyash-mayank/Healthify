import os, json, warnings, time
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.model_selection         import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline                import Pipeline, FeatureUnion
from sklearn.svm                     import LinearSVC
from sklearn.linear_model            import LogisticRegression, SGDClassifier
from sklearn.calibration             import CalibratedClassifierCV
from sklearn.preprocessing           import LabelEncoder
from sklearn.metrics                 import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

BASE     = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(BASE, "checkpoints")
OUT_DIR  = os.path.join(BASE, "outputs")
PROF_DIR = os.path.join(BASE, "profiler")
for d in [CKPT_DIR, OUT_DIR, PROF_DIR]:
    os.makedirs(d, exist_ok=True)

CATEGORY_MAP = {
    "epilepsy":"neurological","migraine":"neurological","stroke":"neurological",
    "diabetic_neuropathy":"neurological","dementia":"neurological","parkinsons":"neurological",
    "dengue":"vector_borne","malaria":"vector_borne","chikungunya":"vector_borne",
    "kala_azar":"vector_borne","japanese_encephalitis":"vector_borne","scrub_typhus":"vector_borne",
    "tuberculosis":"respiratory","copd":"respiratory","asthma":"respiratory","pneumonia":"respiratory",
}
DISPLAY = {
    "epilepsy":"Epilepsy","migraine":"Migraine","stroke":"Stroke",
    "diabetic_neuropathy":"Diabetic Neuropathy","dementia":"Dementia","parkinsons":"Parkinson's",
    "dengue":"Dengue","malaria":"Malaria","chikungunya":"Chikungunya",
    "kala_azar":"Kala-Azar","japanese_encephalitis":"Japanese Encephalitis","scrub_typhus":"Scrub Typhus",
    "tuberculosis":"Tuberculosis","copd":"COPD","asthma":"Asthma","pneumonia":"Pneumonia",
}

# 1. LOAD
print("== Loading data ==")
df1 = pd.read_csv(os.path.join(BASE,"data","healthai_scraped_dataset_12000.csv"))
df2 = pd.read_csv(os.path.join(BASE,"data","respiratory_scraped_apify_v3.csv"))
df  = pd.concat([df1[["label","input_text"]], df2[["label","input_text"]]], ignore_index=True)
df  = df.dropna().query("input_text.str.strip().str.len() > 5").reset_index(drop=True)
X, y = df["input_text"].values, df["label"].values
print(f"Total: {len(df):,} | {df['label'].nunique()} diseases")

# 2. SPLIT
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
print(f"Train:{len(X_tr):,}  Val:{len(X_val):,}  Test:{len(X_te):,}")

le = LabelEncoder(); le.fit(y)

# 3. PIPELINE — TF-IDF (word+char) → CalibratedLinearSVC
# This is the gold standard for medical text classification
print("\n== Training TF-IDF + CalibratedLinearSVC ==")
pipe = Pipeline([
    ("feat", FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1,3), max_features=80000,
            sublinear_tf=True, min_df=2, max_df=0.97,
            token_pattern=r"(?u)\b\w[\w\-\.]+\b")),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3,5), max_features=50000,
            sublinear_tf=True, min_df=3, max_df=0.97)),
    ])),
    ("clf", CalibratedClassifierCV(
        LinearSVC(C=1.5, max_iter=5000, class_weight="balanced"), cv=3)),
])

t0 = time.time()
pipe.fit(X_tr, y_tr)
elapsed = time.time() - t0
print(f"Done in {elapsed:.1f}s")

# 4. EVALUATE
val_p = pipe.predict(X_val)
te_p  = pipe.predict(X_te)
val_acc = accuracy_score(y_val, val_p)
te_acc  = accuracy_score(y_te, te_p)
print(f"\n✅ Validation : {val_acc*100:.2f}%")
print(f"✅ Test       : {te_acc*100:.2f}%")
print(f"\n{'🎯 TARGET ≥95% ACHIEVED!' if te_acc>=0.95 else '⚠️ Below target'}")
print("\n" + classification_report(y_te, te_p, digits=4))

# Confusion matrix plot
classes = le.classes_
cm = confusion_matrix(y_te, te_p, labels=classes)
fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[DISPLAY.get(c,c) for c in classes],
            yticklabels=[DISPLAY.get(c,c) for c in classes], ax=ax)
ax.set_title(f"HealthAI Confusion Matrix | Test Acc: {te_acc*100:.2f}%", fontsize=13, pad=10)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.xticks(rotation=45, ha="right", fontsize=8); plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR,"confusion_matrix.png"), dpi=150); plt.close()

# Per-class bar chart
pca = {DISPLAY.get(c,c): accuracy_score(y_te[y_te==c], te_p[y_te==c]) for c in classes}
col = ["#22c55e" if v>=0.95 else "#f59e0b" if v>=0.90 else "#ef4444" for v in pca.values()]
fig, ax = plt.subplots(figsize=(14,6))
bars = ax.bar(pca.keys(), pca.values(), color=col, edgecolor="white")
ax.axhline(0.95, color="red", linestyle="--", lw=1.5, label="95% target")
ax.set_ylim(0.80,1.01); ax.set_ylabel("Accuracy"); ax.legend()
ax.set_title("Per-Class Accuracy — HealthAI")
plt.xticks(rotation=45, ha="right", fontsize=8)
for bar, val in zip(bars, pca.values()):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
            f"{val:.1%}", ha="center", va="bottom", fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR,"per_class_accuracy.png"), dpi=150); plt.close()
print("Charts saved → outputs/")

# 5-fold CV
print("\n== 5-Fold CV ==")
cv_scores = cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring="accuracy", n_jobs=-1)
print(f"CV: {[f'{s:.4f}' for s in cv_scores]}")
print(f"Mean: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# 5. SAVE
print("\n== Saving Artifacts ==")
joblib.dump(pipe, os.path.join(CKPT_DIR,"healthai_model_v6.pkl"), compress=3)
joblib.dump(le,   os.path.join(CKPT_DIR,"label_encoder.pkl"))

# Save profiler centroids
feat_layer = pipe.named_steps["feat"]
X_all_f = feat_layer.transform(X)
centroids = {cls: X_all_f[y==cls].mean(axis=0).A.flatten() for cls in le.classes_}
joblib.dump({"centroids":centroids,"classes":list(le.classes_),
             "category_map":CATEGORY_MAP,"display_names":DISPLAY},
            os.path.join(PROF_DIR,"tfidf_profiler_dict.pkl"))

meta = {
    "model_version":"v6","num_classes":int(len(le.classes_)),
    "classes":list(le.classes_),"category_map":CATEGORY_MAP,"display_names":DISPLAY,
    "val_accuracy":round(float(val_acc),4),"test_accuracy":round(float(te_acc),4),
    "cv_mean":round(float(cv_scores.mean()),4),"cv_std":round(float(cv_scores.std()),4),
    "train_samples":len(X_tr),"test_samples":len(X_te),
}
with open(os.path.join(OUT_DIR,"model_metadata.json"),"w") as f:
    json.dump(meta, f, indent=2)

print("✅ healthai_model_v6.pkl     → checkpoints/")
print("✅ label_encoder.pkl         → checkpoints/")
print("✅ tfidf_profiler_dict.pkl   → profiler/")
print("✅ model_metadata.json       → outputs/")
print(f"\n{'='*50}")
print(f"FINAL | Val:{val_acc*100:.2f}% | Test:{te_acc*100:.2f}% | CV:{cv_scores.mean()*100:.2f}%")
print(f"{'='*50}\n")
