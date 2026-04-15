# CreditSmart v4.3 — Clean Release (Headless plots, SHAP-ready, stable outputs)
# Run:
#   python v4_3_creditsmart.py --data "loan_data (1).csv"

import argparse, sys, json, warnings
warnings.filterwarnings("ignore")

# Headless matplotlib to avoid Tkinter warnings on Windows
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix
)

import shap
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance


# -------- Feature Engineering --------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if 'purpose' in df.columns and df['purpose'].dtype == 'object':
        df['purpose'] = LabelEncoder().fit_transform(df['purpose'])

    if {'revol.bal','days.with.cr.line'}.issubset(df.columns):
        df['credit_utilization_rate'] = df['revol.bal'] / (df['days.with.cr.line'] + 1.0)

    if {'log.annual.inc','installment'}.issubset(df.columns):
        df['income_to_installment'] = df['log.annual.inc'] / (df['installment'] + 1.0)

    if 'fico' in df.columns:
        df['fico_bucket'] = pd.cut(
            df['fico'], bins=[-np.inf,600,650,700,750,800,np.inf],
            labels=[0,1,2,3,4,5]
        ).astype(int)

    if {'int.rate','fico'}.issubset(df.columns):
        df['rate_fico_interact'] = df['int.rate'] * (850 - df['fico'])

    if {'dti','log.annual.inc'}.issubset(df.columns):
        df['dti_per_income'] = df['dti'] / (df['log.annual.inc'] + 1.0)

    return df


# -------- Models --------
def build_models():
    lr = LogisticRegression(max_iter=2000, class_weight='balanced', solver='liblinear', random_state=42)

    rf = RandomForestClassifier(
        n_estimators=500, max_depth=12, min_samples_split=10, min_samples_leaf=4,
        class_weight='balanced', n_jobs=-1, random_state=42
    )

    xgb = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.8,
        reg_lambda=1.0, reg_alpha=0.0,
        eval_metric='logloss', tree_method='hist', random_state=42
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stack = StackingClassifier(
        estimators=[('lr', lr), ('rf', rf), ('xgb', xgb)],
        final_estimator=LogisticRegression(max_iter=2000),
        cv=skf, n_jobs=-1
    )
    return lr, rf, xgb, stack


# -------- Metrics --------
def threshold_from_validation(y_true, y_prob):
    p, r, thr = precision_recall_curve(y_true, y_prob)
    f1 = np.where((p+r)>0, 2*p*r/(p+r), 0)
    i = np.nanargmax(f1)
    return thr[max(i-1, 0)] if i >= 1 else 0.5

def evaluate(name, y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }


# -------- Plots --------
def plot_curves(y_true, y_prob, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_true,y_prob):.3f}")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curve"); plt.legend()
    plt.tight_layout(); plt.savefig(out_dir/"roc_curve.png", dpi=200); plt.close()

    p, r, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(6,5)); plt.plot(r,p)
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall Curve")
    plt.tight_layout(); plt.savefig(out_dir/"pr_curve.png", dpi=200); plt.close()

def plot_confusion(y_true, y_prob, thr, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (y_prob >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest'); plt.title(f"Confusion Matrix @ thr={thr:.2f}")
    plt.colorbar(); ticks = np.arange(2)
    plt.xticks(ticks, ['Good (0)','Risk (1)']); plt.yticks(ticks, ['Good (0)','Risk (1)'])
    t = cm.max()/2.
    for i in range(2):
        for j in range(2):
            plt.text(j,i,format(cm[i,j],'d'),ha="center",color="white" if cm[i,j]>t else "black")
    plt.ylabel('True'); plt.xlabel('Pred'); plt.tight_layout()
    plt.savefig(out_dir/"confusion_matrix.png", dpi=200); plt.close()


# -------- SHAP + Fallback --------
def shap_plots_xgb(model_xgb, X_train_fit, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    explainer = shap.TreeExplainer(model_xgb)
    background = shap.sample(X_train_fit, 5000, random_state=42) if X_train_fit.shape[0] > 5000 else X_train_fit
    shap_values = explainer(background)

    plt.figure(figsize=(8,6))
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout(); plt.savefig(out_dir/"shap_summary.png", dpi=200); plt.close()

    plt.figure(figsize=(8,6))
    shap.plots.beeswarm(shap_values, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(out_dir/"shap_beeswarm.png", dpi=200); plt.close()

    print("[INFO] SHAP plots generated →", out_dir)

def feature_importance_xgb(model_xgb, X_train_fit, y_train, out_dir: Path):
    print("[INFO] Using Permutation Feature Importance (PFI) fallback...")
    r = permutation_importance(model_xgb, X_train_fit, y_train, n_repeats=10, random_state=42)
    imp = pd.DataFrame({'Feature Index': np.arange(X_train_fit.shape[1]), 'Importance': r.importances_mean})
    imp = imp.sort_values(by='Importance', ascending=False).head(20)

    plt.figure(figsize=(8,6))
    plt.barh(imp['Feature Index'].astype(str), imp['Importance'])
    plt.gca().invert_yaxis()
    plt.xlabel('Importance'); plt.ylabel('Feature Index')
    plt.title('Permutation Feature Importance (Top 20)')
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(); plt.savefig(out_dir/"pfi_importance.png", dpi=200); plt.close()
    print("[INFO] PFI plot saved :", out_dir)


# -------- Main --------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=str, default='loan_data (1).csv')
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] Data not found: {data_path}"); sys.exit(1)

    df = pd.read_csv(data_path)
    if 'not.fully.paid' not in df.columns:
        print("[ERROR] Target 'not.fully.paid' missing."); sys.exit(1)

    df = engineer_features(df)
    y = df['not.fully.paid'].astype(int)
    X = df.drop(columns=['not.fully.paid'])
    num_cols = X.columns.tolist()

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=42
    )

    pre = ColumnTransformer([('num', StandardScaler(), num_cols)], remainder='drop')
    lr, rf, xgb, stack = build_models()

    def pipe(est):
        return ImbPipeline([('pre', pre), ('sm', SMOTE(random_state=42)), ('clf', est)])

    models = {
        "Logistic Regression": pipe(lr),
        "Random Forest": pipe(rf),
        "XGBoost": pipe(xgb),
        "CreditSmart (Stacked Ensemble)": pipe(stack)
    }

    out = Path('artifacts'); out.mkdir(exist_ok=True)
    metrics, thresholds = [], {}

    for name, p in models.items():
        print(f"[TRAIN] {name}")
        p.fit(X_train, y_train)

        val_prob = p.predict_proba(X_val)[:,1]
        thr = threshold_from_validation(y_val, val_prob)
        thresholds[name] = thr

        test_prob = p.predict_proba(X_test)[:,1]
        metrics.append(evaluate(name, y_test, test_prob, thr))

        if name == "CreditSmart (Stacked Ensemble)":
            plot_curves(y_test, test_prob, out)
            plot_confusion(y_test, test_prob, thr, out)

        if name == "XGBoost":
            xgb_fitted = p.named_steps['clf']
            X_train_fit = pre.fit_transform(X_train, y_train)
            try:
                shap_plots_xgb(xgb_fitted, X_train_fit, out)
            except Exception as e:
                print("[SHAP] Failed:", e)
                feature_importance_xgb(xgb_fitted, X_train_fit, y_train, out)

    res = pd.DataFrame(metrics).sort_values(by="ROC-AUC", ascending=False)
    res.to_csv(out/'metrics_table.csv', index=False)

    print("\n=== CreditSmart v4.3 — Test Metrics (F1-tuned threshold) ===")
    print(res.to_string(index=False))
    print("\nThresholds:", {k: round(v,3) for k,v in thresholds.items()})
    print(f"\nArtifacts saved to: {out.resolve()}")
    print("Done.")


if __name__ == "__main__":
    main()
