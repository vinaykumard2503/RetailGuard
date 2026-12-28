import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load and clean the data
df = pd.read_csv("online_shoppers_intention.csv")
df.columns = df.columns.str.strip()
df = df.drop_duplicates().copy()

# Convert True/False columns into 1/0 numbers
df["Revenue"] = (
    df["Revenue"].astype(str).str.strip().str.lower().isin(["true", "1"]).astype(int)
)
df["Weekend"] = (
    df["Weekend"].astype(str).str.strip().str.lower().isin(["true", "1"]).astype(int)
)

# Make sure numeric code columns are clean integers
for col in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

# 2. Separate inputs (X = clues) and target (y = what we want to predict)
X = df.drop(columns=["Revenue"])
y = df["Revenue"]

# Category columns vs normal number columns
cat_cols = [
    "Month",
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]
num_cols = [col for col in X.columns if col not in cat_cols]

# 3. Split data: 80% for studying (train), 20% for a hidden exam (test)
# stratify=y keeps the buyer ratio roughly equal in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)


# Helper that builds a fresh data-prep step for each model
def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )


# 4. Build two models to compare
models = {
    "Logistic Regression": Pipeline(
        [
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    ),
    "Random Forest": Pipeline(
        [
            ("prep", make_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    ),
}

best_name = None
best_model = None
best_roc = -1.0
best_probs = None

# 5. Train each model and grade it on the hidden test exam
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]  # chance of buying (0.0 to 1.0)
    preds = (probs >= 0.50).astype(int)       # yes/no guess at 50% cutoff

    acc = accuracy_score(y_test, preds)
    roc = roc_auc_score(y_test, probs)
    pr = average_precision_score(y_test, probs)
    f1 = f1_score(y_test, preds, zero_division=0)

    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.3f}")
    print(f"ROC-AUC  : {roc:.3f}")
    print(f"PR-AUC   : {pr:.3f}")
    print(f"F1-Score : {f1:.3f}")

    if roc > best_roc:
        best_roc = roc
        best_name = name
        best_model = pipe
        best_probs = probs

# 6. Show detailed report for the winning model
best_preds = (best_probs >= 0.50).astype(int)
print(f"\nWinner: {best_name} (ROC-AUC = {best_roc:.3f})")
print("\nDetailed Report (1 = Purchase, 0 = No Purchase):")
print(classification_report(y_test, best_preds, digits=3))

# 7. Show top 5 clues if Random Forest won
if best_name == "Random Forest":
    feature_names = best_model.named_steps["prep"].get_feature_names_out()
    importances = best_model.named_steps["clf"].feature_importances_
    top_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(5)
    )
    print("Top 5 clues the model relied on:")
    for _, row in top_df.iterrows():
        clean = row["feature"].replace("num__", "").replace("cat__", "")
        print(f"  - {clean}: {row['importance']:.3f}")

# 8. Save the winning model and dropdown info for the web app
month_order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
months = [m for m in month_order if m in df["Month"].unique()] + sorted(
    set(df["Month"].unique()) - set(month_order)
)

model_info = {
    "model_name": best_name,
    "total_rows": int(len(df)),
    "conversion_rate": float(y.mean()),
    "roc_auc": float(best_roc),
    "pr_auc": float(average_precision_score(y_test, best_probs)),
    "precision": float(precision_score(y_test, best_preds, zero_division=0)),
    "recall": float(recall_score(y_test, best_preds, zero_division=0)),
    "test_probs": best_probs.tolist(),
    "months": months,
    "visitor_types": sorted(df["VisitorType"].astype(str).unique().tolist()),
    "operating_systems": sorted(df["OperatingSystems"].unique().tolist()),
    "browsers": sorted(df["Browser"].unique().tolist()),
    "regions": sorted(df["Region"].unique().tolist()),
    "traffic_types": sorted(df["TrafficType"].unique().tolist()),
}

joblib.dump(best_model, "retailguard_model.joblib")
joblib.dump(model_info, "model_info.joblib")
print("\nSaved retailguard_model.joblib and model_info.joblib!")