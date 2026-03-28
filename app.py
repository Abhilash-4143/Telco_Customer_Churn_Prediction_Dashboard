from flask import Flask, jsonify, request, render_template
import pandas as pd
import numpy as np
import warnings
import os
warnings.filterwarnings("ignore")
 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    accuracy_score, classification_report
)
 
# ─────────────────────────────────────────────
app = Flask(__name__)
 
# ─────────────────────────────────────────────
# GLOBAL: load & cache dataset once at startup
# ─────────────────────────────────────────────
DATA_PATH = "Telco_dataset.csv"
_df_cache = None
_model_cache = {}
 
 
def get_df():
    """Load and clean the dataset once, then cache it."""
    global _df_cache
    if _df_cache is not None:
        return _df_cache
 
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place Telco_dataset.csv in the same folder as app.py"
        )
 
    df = pd.read_csv(DATA_PATH)
 
    # ── Clean ──────────────────────────────────
    df = df.drop_duplicates()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
 
    # Churn → numeric
    df["Churn_bin"] = df["Churn"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)
 
    # Tenure groups
    bins   = [0, 12, 24, 36, 48, 60, 72]
    labels = ["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"]
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=bins, labels=labels, include_lowest=True
    ).astype(str)
 
    # Customer Lifetime Value
    df["CLV"] = (df["MonthlyCharges"] * df["tenure"]).round(2)
 
    # Churn Risk Score (rule-based heuristic)
    df["RiskScore"] = (
        (df["Contract"] == "Month-to-month").astype(int) * 3 +
        (df["InternetService"] == "Fiber optic").astype(int) * 2 +
        (df["OnlineSecurity"] == "No").astype(int) * 2 +
        (df["tenure"] < 12).astype(int) * 2 +
        (df["PaymentMethod"] == "Electronic check").astype(int) * 1
    )
 
    _df_cache = df
    return df
 
 
def apply_filters(df, contract, internet, gender, tenure_min, tenure_max):
    """Apply sidebar filters to dataframe."""
    dff = df.copy()
    if contract and contract != "All":
        dff = dff[dff["Contract"] == contract]
    if internet and internet != "All":
        dff = dff[dff["InternetService"] == internet]
    if gender and gender != "All":
        dff = dff[dff["gender"] == gender]
    dff = dff[(dff["tenure"] >= int(tenure_min)) & (dff["tenure"] <= int(tenure_max))]
    return dff
 
 
def safe_float(v):
    """Convert numpy types to Python float safely."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 4)
    return v
 
 
def df_to_records(df):
    """Convert dataframe to JSON-safe list of dicts."""
    return [{k: safe_float(v) for k, v in row.items()}
            for row in df.to_dict(orient="records")]
 
 
def build_model(df, model_type="Logistic Regression"):
    """Train ML model and return metrics."""
    cache_key = f"{model_type}_{len(df)}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]
 
    feature_cols = [
        "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
        "Contract", "InternetService", "OnlineSecurity", "TechSupport",
        "PaymentMethod", "PaperlessBilling", "Partner", "Dependents",
        "PhoneService", "MultipleLines", "OnlineBackup", "DeviceProtection",
        "StreamingTV", "StreamingMovies"
    ]
    available = [c for c in feature_cols if c in df.columns]
 
    df_enc = pd.get_dummies(df[available + ["Churn_bin"]], drop_first=True).fillna(0)
    X = df_enc.drop("Churn_bin", axis=1)
    y = df_enc["Churn_bin"]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
 
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
 
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    model = models.get(model_type, models["Logistic Regression"])
    model.fit(X_train_s, y_train)
 
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)
    acc     = accuracy_score(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    cm      = confusion_matrix(y_test, y_pred).tolist()
    report  = classification_report(y_test, y_pred,
                                    target_names=["Retained", "Churned"],
                                    output_dict=True)
 
    # Feature importance
    if hasattr(model, "coef_"):
        imp = pd.DataFrame({
            "feature": X.columns,
            "importance": model.coef_[0]
        })
    else:
        imp = pd.DataFrame({
            "feature": X.columns,
            "importance": model.feature_importances_
        })
    imp["abs"] = imp["importance"].abs()
    imp = imp.sort_values("abs", ascending=False).head(15)
 
    result = {
        "auc":        round(auc, 4),
        "accuracy":   round(acc, 4),
        "cm":         cm,
        "fpr":        [round(v, 4) for v in fpr.tolist()],
        "tpr":        [round(v, 4) for v in tpr.tolist()],
        "report":     report,
        "features":   imp["feature"].tolist(),
        "importances":[round(float(v), 4) for v in imp["importance"].tolist()],
        "model_obj":  model,
        "scaler":     scaler,
        "X_cols":     list(X.columns),
        "y_proba_retained": [round(v, 4) for v in y_proba[y_test == 0].tolist()[:300]],
        "y_proba_churned":  [round(v, 4) for v in y_proba[y_test == 1].tolist()[:300]],
    }
    _model_cache[cache_key] = result
    return result
 
 
# ══════════════════════════════════════════════
# ROUTE: Serve HTML frontend
# ══════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")
 
 
# ══════════════════════════════════════════════
# API: Filter options (dropdown values)
# ══════════════════════════════════════════════
@app.route("/api/filters")
def api_filters():
    df = get_df()
    return jsonify({
        "contracts":  ["All"] + sorted(df["Contract"].unique().tolist()),
        "internet":   ["All"] + sorted(df["InternetService"].unique().tolist()),
        "genders":    ["All"] + sorted(df["gender"].unique().tolist()),
        "tenure_min": int(df["tenure"].min()),
        "tenure_max": int(df["tenure"].max()),
    })
 
 
# ══════════════════════════════════════════════
# API: Overview KPIs + charts
# ══════════════════════════════════════════════
@app.route("/api/overview")
def api_overview():
    df  = get_df()
    dff = apply_filters(
        df,
        request.args.get("contract", "All"),
        request.args.get("internet", "All"),
        request.args.get("gender", "All"),
        request.args.get("tenure_min", 0),
        request.args.get("tenure_max", 72),
    )
 
    total      = len(dff)
    churned    = int(dff["Churn_bin"].sum())
    retained   = total - churned
    churn_rate = round(float(dff["Churn_bin"].mean()) * 100, 2)
    avg_tenure = round(float(dff["tenure"].mean()), 1)
    avg_monthly= round(float(dff["MonthlyCharges"].mean()), 2)
    avg_clv    = round(float(dff["CLV"].mean()), 0)
    rev_at_risk= round(float(dff[dff["Churn_bin"] == 1]["MonthlyCharges"].sum()), 0)
 
    # Tenure distribution
    bins   = list(range(0, 75, 3))
    ret_hist, _  = np.histogram(dff[dff["Churn_bin"]==0]["tenure"], bins=bins)
    ch_hist, _   = np.histogram(dff[dff["Churn_bin"]==1]["tenure"], bins=bins)
    hist_labels  = [f"{b}-{b+3}" for b in bins[:-1]]
 
    # Monthly charges distribution
    mc_bins   = list(range(15, 125, 5))
    mc_ret, _ = np.histogram(dff[dff["Churn_bin"]==0]["MonthlyCharges"], bins=mc_bins)
    mc_ch,  _ = np.histogram(dff[dff["Churn_bin"]==1]["MonthlyCharges"], bins=mc_bins)
    mc_labels = [f"${b}" for b in mc_bins[:-1]]
 
    # Contract churn
    contract_g = (
        dff.groupby("Contract")["Churn_bin"].mean() * 100
    ).round(2).reset_index()
 
    return jsonify({
        "kpis": {
            "total":       total,
            "churned":     churned,
            "retained":    retained,
            "churn_rate":  churn_rate,
            "avg_tenure":  avg_tenure,
            "avg_monthly": avg_monthly,
            "avg_clv":     int(avg_clv),
            "rev_at_risk": int(rev_at_risk),
            "save_potential": int(rev_at_risk * 0.3),
        },
        "tenure_hist": {
            "labels":    hist_labels,
            "retained":  ret_hist.tolist(),
            "churned":   ch_hist.tolist(),
        },
        "monthly_hist": {
            "labels":   mc_labels,
            "retained": mc_ret.tolist(),
            "churned":  mc_ch.tolist(),
        },
        "contract_churn": {
            "labels": contract_g["Contract"].tolist(),
            "values": contract_g["Churn_bin"].tolist(),
        },
    })
 
 
# ══════════════════════════════════════════════
# API: Churn Analysis
# ══════════════════════════════════════════════
@app.route("/api/churn")
def api_churn():
    df  = get_df()
    dff = apply_filters(
        df,
        request.args.get("contract", "All"),
        request.args.get("internet", "All"),
        request.args.get("gender", "All"),
        request.args.get("tenure_min", 0),
        request.args.get("tenure_max", 72),
    )
 
    def grp(col):
        g = (dff.groupby(col)["Churn_bin"].mean() * 100).round(2).reset_index()
        return {"labels": g[col].tolist(), "values": g["Churn_bin"].tolist()}
 
    # Tenure group churn
    tg = dff.groupby("TenureGroup").agg(
        Count=("Churn_bin", "count"),
        Churned=("Churn_bin", "sum")
    ).reset_index()
    tg["ChurnRate"] = (tg["Churned"] / tg["Count"] * 100).round(2)
 
    # Heatmap: Contract × InternetService
    hmap = dff.groupby(["Contract", "InternetService"])["Churn_bin"].mean()
    contracts  = sorted(dff["Contract"].unique().tolist())
    internets  = sorted(dff["InternetService"].unique().tolist())
    hmap_data  = []
    for c in contracts:
        row = []
        for i in internets:
            try:
                row.append(round(float(hmap.loc[c, i]) * 100, 1))
            except Exception:
                row.append(0.0)
        hmap_data.append(row)
 
    return jsonify({
        "payment":        grp("PaymentMethod"),
        "internet":       grp("InternetService"),
        "online_security":grp("OnlineSecurity"),
        "tech_support":   grp("TechSupport"),
        "contract":       grp("Contract"),
        "gender":         grp("gender"),
        "senior":         grp("SeniorCitizen"),
        "paperless":      grp("PaperlessBilling"),
        "tenure_group": {
            "labels":    tg["TenureGroup"].tolist(),
            "values":    tg["ChurnRate"].tolist(),
            "counts":    tg["Count"].tolist(),
        },
        "heatmap": {
            "x": internets,
            "y": contracts,
            "z": hmap_data,
        },
    })
 
 
# ══════════════════════════════════════════════
# API: Cohort Analysis
# ══════════════════════════════════════════════
@app.route("/api/cohort")
def api_cohort():
    df  = get_df()
    dff = apply_filters(
        df,
        request.args.get("contract", "All"),
        request.args.get("internet", "All"),
        request.args.get("gender", "All"),
        request.args.get("tenure_min", 0),
        request.args.get("tenure_max", 72),
    )
 
    cohort = (
        dff.groupby(["Contract", "TenureGroup"])
           .agg(Customers=("customerID", "count"), Churned=("Churn_bin", "sum"))
           .reset_index()
    )
    cohort["Retention"] = (
        (1 - cohort["Churned"] / cohort["Customers"]) * 100
    ).round(1)
 
    contracts  = sorted(dff["Contract"].unique().tolist())
    tgroups    = ["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"]
    tgroups    = [t for t in tgroups if t in dff["TenureGroup"].unique()]
 
    pivot = []
    for c in contracts:
        row = []
        for t in tgroups:
            mask = (cohort["Contract"] == c) & (cohort["TenureGroup"] == t)
            val  = cohort.loc[mask, "Retention"].values
            row.append(round(float(val[0]), 1) if len(val) > 0 else 0.0)
        pivot.append(row)
 
    # Segment retention bars
    seg_col = request.args.get("seg", "Contract")
    if seg_col not in dff.columns:
        seg_col = "Contract"
    seg = (
        dff.groupby(seg_col)
           .agg(Total=("Churn_bin", "count"), Churned=("Churn_bin", "sum"))
           .reset_index()
    )
    seg["ChurnRate"]     = (seg["Churned"] / seg["Total"] * 100).round(2)
    seg["RetentionRate"] = (100 - seg["ChurnRate"]).round(2)
    seg = seg.sort_values("RetentionRate")
 
    return jsonify({
        "heatmap": {
            "x": tgroups,
            "y": contracts,
            "z": pivot,
        },
        "segments": {
            "labels":    seg[seg_col].tolist(),
            "retention": seg["RetentionRate"].tolist(),
            "churn":     seg["ChurnRate"].tolist(),
            "total":     seg["Total"].tolist(),
        },
    })
 
 
# ══════════════════════════════════════════════
# API: CLV Analysis
# ══════════════════════════════════════════════
@app.route("/api/clv")
def api_clv():
    df  = get_df()
    dff = apply_filters(
        df,
        request.args.get("contract", "All"),
        request.args.get("internet", "All"),
        request.args.get("gender", "All"),
        request.args.get("tenure_min", 0),
        request.args.get("tenure_max", 72),
    )
 
    avg_clv_all = round(float(dff["CLV"].mean()), 0)
    avg_clv_ret = round(float(dff[dff["Churn_bin"]==0]["CLV"].mean()), 0)
    avg_clv_ch  = round(float(dff[dff["Churn_bin"]==1]["CLV"].mean()), 0)
    lost_clv    = round(float(dff[dff["Churn_bin"]==1]["CLV"].sum()), 0)
 
    # CLV by contract
    clv_c = dff.groupby("Contract")["CLV"].mean().round(0).reset_index()
 
    # CLV by tenure group
    clv_t = dff.groupby("TenureGroup")["CLV"].mean().round(0).reset_index()
    tgroups = ["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"]
    clv_t = clv_t[clv_t["TenureGroup"].isin(tgroups)]
 
    # CLV histograms
    max_clv = min(float(dff["CLV"].max()), 8000)
    clv_bins = np.linspace(0, max_clv, 40)
    clv_ret_hist, _ = np.histogram(dff[dff["Churn_bin"]==0]["CLV"].clip(upper=max_clv), bins=clv_bins)
    clv_ch_hist,  _ = np.histogram(dff[dff["Churn_bin"]==1]["CLV"].clip(upper=max_clv), bins=clv_bins)
    clv_labels = [f"${int(b):,}" for b in clv_bins[:-1]]
 
    # Scatter sample
    sample = dff.sample(min(500, len(dff)), random_state=42)
    scatter = {
        "tenure":         sample["tenure"].tolist(),
        "monthly":        sample["MonthlyCharges"].round(2).tolist(),
        "clv":            sample["CLV"].tolist(),
        "churn":          sample["Churn"].tolist(),
        "contract":       sample["Contract"].tolist(),
    }
 
    return jsonify({
        "kpis": {
            "avg_clv_all": int(avg_clv_all),
            "avg_clv_ret": int(avg_clv_ret),
            "avg_clv_ch":  int(avg_clv_ch),
            "lost_clv":    int(lost_clv),
        },
        "by_contract": {
            "labels": clv_c["Contract"].tolist(),
            "values": [int(v) for v in clv_c["CLV"].tolist()],
        },
        "by_tenure": {
            "labels": clv_t["TenureGroup"].tolist(),
            "values": [int(v) for v in clv_t["CLV"].tolist()],
        },
        "histogram": {
            "labels":   clv_labels,
            "retained": clv_ret_hist.tolist(),
            "churned":  clv_ch_hist.tolist(),
        },
        "scatter": scatter,
    })
 
 
# ══════════════════════════════════════════════
# API: ML Model
# ══════════════════════════════════════════════
@app.route("/api/model")
def api_model():
    df         = get_df()
    model_type = request.args.get("type", "Logistic Regression")
    result     = build_model(df, model_type)
 
    return jsonify({
        "auc":       result["auc"],
        "accuracy":  result["accuracy"],
        "cm":        result["cm"],
        "fpr":       result["fpr"][::5],   # downsample for chart
        "tpr":       result["tpr"][::5],
        "features":  result["features"],
        "importances": result["importances"],
        "precision_churned": round(result["report"]["Churned"]["precision"], 4),
        "recall_churned":    round(result["report"]["Churned"]["recall"], 4),
        "f1_churned":        round(result["report"]["Churned"]["f1-score"], 4),
        "score_retained": result["y_proba_retained"],
        "score_churned":  result["y_proba_churned"],
    })
 
 
# ══════════════════════════════════════════════
# API: Predict single customer
# ══════════════════════════════════════════════
@app.route("/api/predict", methods=["POST"])
def api_predict():
    df   = get_df()
    data = request.get_json()
 
    model_type = data.get("model_type", "Logistic Regression")
    result     = build_model(df, model_type)
    model      = result["model_obj"]
    scaler     = result["scaler"]
    X_cols     = result["X_cols"]
 
    customer = {
        "tenure":           int(data.get("tenure", 12)),
        "MonthlyCharges":   float(data.get("monthly_charges", 65)),
        "TotalCharges":     float(data.get("total_charges", 780)),
        "SeniorCitizen":    int(data.get("senior_citizen", 0)),
        "Contract":         data.get("contract", "Month-to-month"),
        "InternetService":  data.get("internet_service", "DSL"),
        "OnlineSecurity":   data.get("online_security", "No"),
        "TechSupport":      data.get("tech_support", "No"),
        "PaymentMethod":    data.get("payment_method", "Electronic check"),
        "PaperlessBilling": data.get("paperless_billing", "Yes"),
        "Partner":          data.get("partner", "No"),
        "Dependents":       data.get("dependents", "No"),
        "PhoneService":     data.get("phone_service", "Yes"),
        "MultipleLines":    data.get("multiple_lines", "No"),
        "OnlineBackup":     data.get("online_backup", "No"),
        "DeviceProtection": data.get("device_protection", "No"),
        "StreamingTV":      data.get("streaming_tv", "No"),
        "StreamingMovies":  data.get("streaming_movies", "No"),
    }
 
    input_df  = pd.DataFrame([customer])
    input_enc = pd.get_dummies(input_df, drop_first=True).reindex(
        columns=X_cols, fill_value=0
    )
    input_s   = scaler.transform(input_enc)
    prob      = round(float(model.predict_proba(input_s)[0][1]), 4)
 
    # Risk level
    if prob > 0.65:
        risk = "HIGH"
    elif prob > 0.40:
        risk = "MEDIUM"
    else:
        risk = "LOW"
 
    # Personalised tips
    tips = []
    if customer["Contract"] == "Month-to-month":
        tips.append("💡 Offer 15% discount to upgrade to annual contract")
    if customer["OnlineSecurity"] in ["No", "No internet service"]:
        tips.append("🛡️ Offer free 3-month Online Security trial")
    if customer["PaymentMethod"] == "Electronic check":
        tips.append("💳 Incentivise switch to auto-pay ($5/month credit)")
    if customer["tenure"] < 12:
        tips.append("🎁 Enrol in early loyalty programme — first-year rewards")
    if customer["TechSupport"] in ["No", "No internet service"]:
        tips.append("📞 Schedule a free Tech Support consultation")
 
    return jsonify({
        "probability": prob,
        "probability_pct": round(prob * 100, 1),
        "prediction": "Churner" if prob > 0.5 else "Retained",
        "risk_level": risk,
        "tips": tips,
    })
 
 
# ══════════════════════════════════════════════
# API: Raw data table (paginated)
# ══════════════════════════════════════════════
@app.route("/api/data")
def api_data():
    df  = get_df()
    dff = apply_filters(
        df,
        request.args.get("contract", "All"),
        request.args.get("internet", "All"),
        request.args.get("gender", "All"),
        request.args.get("tenure_min", 0),
        request.args.get("tenure_max", 72),
    )
 
    search = request.args.get("search", "").strip().lower()
    page   = int(request.args.get("page", 1))
    size   = int(request.args.get("size", 50))
 
    cols = ["customerID", "gender", "SeniorCitizen", "tenure", "TenureGroup",
            "Contract", "InternetService", "MonthlyCharges",
            "TotalCharges", "CLV", "PaymentMethod", "Churn", "RiskScore"]
    cols = [c for c in cols if c in dff.columns]
 
    if search:
        mask = dff[cols].astype(str).apply(
            lambda col: col.str.lower().str.contains(search)
        ).any(axis=1)
        dff = dff[mask]
 
    total   = len(dff)
    start   = (page - 1) * size
    end     = start + size
    page_df = dff[cols].iloc[start:end]
 
    return jsonify({
        "total":   total,
        "page":    page,
        "pages":   int(np.ceil(total / size)),
        "data":    df_to_records(page_df),
        "columns": cols,
    })
 
 
# ══════════════════════════════════════════════
# API: EDA — any column vs churn
# ══════════════════════════════════════════════
@app.route("/api/eda")
def api_eda():
    df  = get_df()
    dff = apply_filters(
        df,
        request.args.get("contract", "All"),
        request.args.get("internet", "All"),
        request.args.get("gender", "All"),
        request.args.get("tenure_min", 0),
        request.args.get("tenure_max", 72),
    )
    col = request.args.get("col", "Contract")
 
    if col not in dff.columns:
        return jsonify({"error": f"Column '{col}' not found"}), 400
 
    g = dff.groupby(col).agg(
        Count=("Churn_bin", "count"),
        Churned=("Churn_bin", "sum")
    ).reset_index()
    g["Retained"]  = g["Count"] - g["Churned"]
    g["ChurnRate"] = (g["Churned"] / g["Count"] * 100).round(2)
    g = g.sort_values("ChurnRate", ascending=False)
 
    return jsonify({
        "labels":    g[col].astype(str).tolist(),
        "churn_rate":g["ChurnRate"].tolist(),
        "churned":   g["Churned"].tolist(),
        "retained":  g["Retained"].tolist(),
        "total":     g["Count"].tolist(),
    })
 
 
# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  ChurnIQ — Telco Churn Analysis Dashboard")
    print("="*55)
    print(f"  Dataset  : {DATA_PATH}")
    print(f"  Frontend : templates/index.html")
    print(f"  URL      : http://localhost:5000")
    print("="*55 + "\n")
 
    # Pre-load dataset on startup
    try:
        df = get_df()
        print(f"  ✅ Loaded {len(df):,} customers, {len(df.columns)} columns")
    except FileNotFoundError as e:
        print(f"  ⚠️  {e}")
 
    app.run(debug=True, port=5000)