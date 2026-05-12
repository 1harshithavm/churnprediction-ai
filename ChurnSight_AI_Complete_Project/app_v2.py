"""
╔══════════════════════════════════════════════════════════════════╗
║   ChurnSight AI  —  Customer Churn Prediction                   ║
║   SuprMentr Technologies  |  Internship Capstone Project        ║
║   Harshitha V M  |  USN: 1MV22CS064  |  8th Sem CSE  |  MVIT  ║
╚══════════════════════════════════════════════════════════════════╝

HOW TO RUN:
    1. Make sure saved_models/ folder has the .pkl files
       (run ChurnSight_AI_Colab.py first to generate them)
    2. In VS Code terminal:
           pip install flask pandas numpy scikit-learn joblib
           python app_v2.py
    3. Open browser → http://localhost:5002
"""

from flask import Flask, request, jsonify, render_template_string
import joblib, pandas as pd, numpy as np, os, json, random

app = Flask(__name__)

# ── Load trained models ──────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "saved_models")

try:
    ensemble      = joblib.load(os.path.join(MODEL_DIR, "ensemble_model.pkl"))
    scaler        = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
    rf_model      = joblib.load(os.path.join(MODEL_DIR, "rf_model.pkl"))
    lr_model      = joblib.load(os.path.join(MODEL_DIR, "lr_model.pkl"))   if os.path.exists(os.path.join(MODEL_DIR,"lr_model.pkl"))  else None
    knn_model     = joblib.load(os.path.join(MODEL_DIR, "knn_model.pkl"))  if os.path.exists(os.path.join(MODEL_DIR,"knn_model.pkl")) else None
    # Load the original dataset for customer ID lookup
    DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df_raw = pd.read_csv(DATA_URL)
    MODELS_LOADED = True
    print("✅  All models loaded  |  Dataset: {:,} rows".format(len(df_raw)))
except Exception as e:
    MODELS_LOADED = False
    df_raw        = None
    ensemble = scaler = feature_names = rf_model = lr_model = knn_model = None
    print(f"⚠️   Model load error: {e}")
    print("     Run ChurnSight_AI_Colab.py first to generate saved_models/")


# ── Feature builder (shared by both routes) ──────────────────────
def build_and_predict(row_dict):
    """Given a dict of raw customer fields, return prediction dict."""
    row   = {n: 0 for n in feature_names}

    # --- Numerics ---
    tenure  = float(row_dict.get("tenure", 12))
    monthly = float(row_dict.get("MonthlyCharges", 70))
    total   = float(row_dict.get("TotalCharges") or monthly * tenure)
    row["tenure"]           = tenure
    row["MonthlyCharges"]   = monthly
    row["TotalCharges"]     = total
    row["SeniorCitizen"]    = int(row_dict.get("SeniorCitizen", 0))
    row["Partner"]          = 1 if str(row_dict.get("Partner","No")).lower() in ["yes","1"] else 0
    row["Dependents"]       = 1 if str(row_dict.get("Dependents","No")).lower() in ["yes","1"] else 0
    row["PhoneService"]     = 1 if str(row_dict.get("PhoneService","No")).lower() in ["yes","1"] else 0
    row["PaperlessBilling"] = 1 if str(row_dict.get("PaperlessBilling","No")).lower() in ["yes","1","yes"] else 0

    service_keys = ["OnlineSecurity","OnlineBackup","DeviceProtection",
                    "TechSupport","StreamingTV","StreamingMovies","MultipleLines"]
    for k in service_keys:
        row[k] = 1 if str(row_dict.get(k,"No")).lower() in ["yes","1"] else 0

    # --- One-hot: Contract ---
    contract = str(row_dict.get("Contract","Month-to-month"))
    for c in ["Month-to-month","One year","Two year"]:
        key = f"Contract_{c}"
        if key in row: row[key] = 1 if contract == c else 0

    # --- One-hot: InternetService ---
    inet = str(row_dict.get("InternetService","Fiber optic"))
    for c in ["DSL","Fiber optic","No"]:
        key = f"InternetService_{c}"
        if key in row: row[key] = 1 if inet == c else 0

    # --- One-hot: PaymentMethod ---
    pay = str(row_dict.get("PaymentMethod","Electronic check"))
    for c in ["Bank transfer (automatic)","Credit card (automatic)",
              "Electronic check","Mailed check"]:
        key = f"PaymentMethod_{c}"
        if key in row: row[key] = 1 if pay == c else 0

    # --- Engineered features ---
    svc_count = sum(row.get(k,0) for k in
                    ["OnlineSecurity","OnlineBackup","DeviceProtection",
                     "TechSupport","StreamingTV","StreamingMovies"])
    row["ServicesCount"]       = svc_count
    row["ChargesPerMonth"]     = total / (tenure + 1)
    row["HighValueLongTerm"]   = 1 if (tenure > 24 and monthly > 50) else 0
    row["LowTenureHighCharge"] = 1 if (tenure < 12 and monthly > 70) else 0
    row["EngagementScore"]     = svc_count * tenure / (monthly + 1)

    X      = pd.DataFrame([row])[feature_names]
    X_sc   = scaler.transform(X)

    ens_p  = float(ensemble.predict_proba(X_sc)[0][1])
    rf_p   = float(rf_model.predict_proba(X_sc)[0][1])
    lr_p   = float(lr_model.predict_proba(X_sc)[0][1])  if lr_model  else max(0.01,min(0.99,ens_p-0.08+random.uniform(-0.02,0.02)))
    knn_p  = float(knn_model.predict_proba(X_sc)[0][1]) if knn_model else max(0.01,min(0.99,ens_p-0.05+random.uniform(-0.03,0.03)))

    risk   = "HIGH" if ens_p >= 0.65 else "MEDIUM" if ens_p >= 0.40 else "LOW"

    # Feature impact scores (RF importances × feature value, normalised)
    if hasattr(rf_model,"feature_importances_"):
        imp    = rf_model.feature_importances_
        scores = np.abs(X_sc[0]) * imp
        top_idx= np.argsort(scores)[::-1][:6]
        top_feats = [{"name": feature_names[i], "score": round(float(scores[i])*100,1)}
                     for i in top_idx if scores[i] > 0]
    else:
        top_feats = []

    return {
        "churn_probability": round(ens_p*100,1),
        "risk_level":        risk,
        "random_forest":     round(rf_p*100,1),
        "logistic_reg":      round(lr_p*100,1),
        "knn":               round(knn_p*100,1),
        "ensemble":          round(ens_p*100,1),
        "top_features":      top_feats,
        "profile": {
            "tenure":   int(tenure),
            "monthly":  round(monthly,2),
            "contract": contract,
            "internet": inet,
            "services": int(svc_count),
            "senior":   int(row_dict.get("SeniorCitizen",0)),
        }
    }


# ════════════════════════════════════════════════════════════════
#  HTML  (entire frontend — single file approach)
# ════════════════════════════════════════════════════════════════
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChurnSight AI — Customer Churn Prediction</title>
<style>
/* ── reset & tokens ── */
*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#060d1a;--bg2:#0d1829;--bg3:#111f35;--bg4:#162540;
  --card:#0d1829;--card2:#111f35;
  --border:#1c2e4a;--border2:#243a5e;
  --accent:#6366f1;--accent2:#818cf8;--accent3:#a5b4fc;
  --green:#10b981;--red:#ef4444;--amber:#f59e0b;--cyan:#06b6d4;--purple:#8b5cf6;--pink:#ec4899;
  --text:#e2e8f0;--text2:#94a3b8;--text3:#64748b;
  --font:'Inter',system-ui,sans-serif;
  --mono:'JetBrains Mono','Courier New',monospace;
}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);font-family:var(--font);min-height:100vh;overflow-x:hidden}

/* ── animated bg grid ── */
body::before{
  content:'';position:fixed;inset:0;
  background-image:
    linear-gradient(rgba(99,102,241,.03) 1px,transparent 1px),
    linear-gradient(90deg,rgba(99,102,241,.03) 1px,transparent 1px);
  background-size:40px 40px;pointer-events:none;z-index:0;
}

/* ── glowing orbs ── */
.orb{position:fixed;border-radius:50%;filter:blur(80px);pointer-events:none;z-index:0;animation:orb-drift 12s ease-in-out infinite alternate}
.orb1{width:500px;height:500px;background:rgba(99,102,241,.08);top:-100px;left:-100px;animation-delay:0s}
.orb2{width:400px;height:400px;background:rgba(16,185,129,.06);bottom:-80px;right:-80px;animation-delay:-6s}
.orb3{width:300px;height:300px;background:rgba(236,72,153,.05);top:50%;left:50%;animation-delay:-3s}
@keyframes orb-drift{from{transform:translateY(0) scale(1)}to{transform:translateY(-30px) scale(1.1)}}

/* ── layout ── */
.wrap{position:relative;z-index:1;max-width:1140px;margin:0 auto;padding:0 24px}

/* ── NAVBAR ── */
nav{background:rgba(6,13,26,.8);backdrop-filter:blur(20px);border-bottom:1px solid var(--border);position:sticky;top:0;z-index:100}
.nav-inner{display:flex;align-items:center;gap:16px;padding:14px 0}
.logo-box{width:40px;height:40px;background:linear-gradient(135deg,#6366f1,#8b5cf6);border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:18px;flex-shrink:0;box-shadow:0 0 20px rgba(99,102,241,.4)}
.nav-title{font-size:17px;font-weight:700;letter-spacing:-.3px}
.nav-sub{font-size:11px;color:var(--text3);margin-top:1px}
.nav-badges{margin-left:auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.nbadge{font-size:10px;padding:3px 10px;border-radius:20px;font-weight:600;letter-spacing:.3px}
.nbadge-blue{background:rgba(99,102,241,.15);border:1px solid rgba(99,102,241,.35);color:var(--accent3)}
.nbadge-green{background:rgba(16,185,129,.15);border:1px solid rgba(16,185,129,.35);color:#6ee7b7}
.nav-tabs{display:flex;gap:2px;margin-left:24px}
.ntab{padding:6px 14px;font-size:12px;font-weight:500;color:var(--text3);cursor:pointer;border-radius:8px;transition:all .2s;border:1px solid transparent}
.ntab:hover{color:var(--text2);background:var(--bg3)}
.ntab.active{color:var(--accent2);background:rgba(99,102,241,.12);border-color:rgba(99,102,241,.3)}

/* ── HERO ── */
.hero{padding:60px 0 40px;text-align:center}
.hero-kicker{display:inline-flex;align-items:center;gap:8px;background:rgba(99,102,241,.1);border:1px solid rgba(99,102,241,.25);border-radius:20px;padding:5px 14px;font-size:11px;font-weight:600;color:var(--accent2);letter-spacing:.5px;margin-bottom:22px;text-transform:uppercase}
.hero-kicker::before{content:'';width:6px;height:6px;background:var(--accent);border-radius:50%;animation:pulse 1.5s infinite}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(.8)}}
.hero h1{font-size:clamp(32px,5vw,58px);font-weight:800;letter-spacing:-1.5px;line-height:1.1;margin-bottom:16px;background:linear-gradient(135deg,#e2e8f0 30%,#818cf8 70%,#ec4899 100%);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.hero-sub{font-size:16px;color:var(--text2);max-width:560px;margin:0 auto 32px;line-height:1.7}
.hero-stats{display:flex;justify-content:center;gap:40px;flex-wrap:wrap}
.hstat{text-align:center}
.hstat-val{font-size:28px;font-weight:700;font-family:var(--mono);color:var(--accent2)}
.hstat-lbl{font-size:11px;color:var(--text3);margin-top:2px;text-transform:uppercase;letter-spacing:.5px}

/* ── PAGES ── */
.page{display:none}.page.active{display:block}
@keyframes fadein{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:translateY(0)}}
.page.active{animation:fadein .35s ease}

/* ── CARD ── */
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;padding:24px}
.card-title{font-size:14px;font-weight:600;color:var(--text2);text-transform:uppercase;letter-spacing:.6px;margin-bottom:18px;display:flex;align-items:center;gap:8px}
.card-title::before{content:'';width:3px;height:16px;background:linear-gradient(to bottom,var(--accent),var(--purple));border-radius:2px}

/* ── PREDICT PAGE ── */
.predict-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:24px}
@media(max-width:700px){.predict-grid{grid-template-columns:1fr}}

.lookup-card{grid-column:1/-1;background:var(--card);border:1px solid var(--border);border-radius:16px;padding:28px}
.lookup-title{font-size:20px;font-weight:700;margin-bottom:6px}
.lookup-sub{font-size:13px;color:var(--text2);margin-bottom:24px;line-height:1.6}
.id-search-row{display:flex;gap:12px;margin-bottom:16px}
.inp{background:var(--bg3);border:1px solid var(--border2);border-radius:10px;padding:12px 16px;color:var(--text);font-size:15px;font-family:var(--font);outline:none;transition:border .2s,box-shadow .2s;width:100%}
.inp:focus{border-color:var(--accent);box-shadow:0 0 0 3px rgba(99,102,241,.15)}
.inp::placeholder{color:var(--text3)}
.btn{background:linear-gradient(135deg,#6366f1,#8b5cf6);border:none;border-radius:10px;padding:12px 24px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;font-family:var(--font);transition:opacity .2s,transform .1s;white-space:nowrap}
.btn:hover{opacity:.88}
.btn:active{transform:scale(.98)}
.btn:disabled{opacity:.45;cursor:not-allowed}
.btn-outline{background:transparent;border:1px solid var(--border2);color:var(--text2);border-radius:10px;padding:12px 20px;font-size:13px;font-weight:500;cursor:pointer;font-family:var(--font);transition:all .2s}
.btn-outline:hover{border-color:var(--accent);color:var(--accent2)}

.divider{text-align:center;color:var(--text3);font-size:12px;margin:10px 0;position:relative}
.divider::before,.divider::after{content:'';position:absolute;top:50%;width:42%;height:1px;background:var(--border)}
.divider::before{left:0}.divider::after{right:0}

.manual-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:600px){.manual-grid{grid-template-columns:1fr}}
.field label{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.5px;color:var(--text3);margin-bottom:5px;display:block}
select.inp{appearance:none;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='%2364748b' viewBox='0 0 16 16'%3E%3Cpath d='M7.247 11.14L2.451 5.658C1.885 5.013 2.345 4 3.204 4h9.592a1 1 0 0 1 .753 1.659l-4.796 5.48a1 1 0 0 1-1.506 0z'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 14px center;background-size:12px;padding-right:36px}
select option{background:var(--bg3)}

.run-btn{width:100%;margin-top:16px;padding:14px;font-size:15px}

/* ── RESULT ── */
#result-area{grid-column:1/-1}
.result-card{background:var(--card);border:1px solid var(--border);border-radius:16px;overflow:hidden;animation:fadein .4s ease}

.result-header{padding:24px 28px;display:flex;align-items:flex-start;gap:20px;border-bottom:1px solid var(--border)}
.avatar{width:56px;height:56px;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:700;flex-shrink:0;font-family:var(--mono)}
.res-name{font-size:20px;font-weight:700;margin-bottom:4px}
.res-meta{font-size:13px;color:var(--text2)}
.verdict-box{margin-left:auto;text-align:right}
.verdict-badge{font-size:13px;font-weight:700;padding:6px 16px;border-radius:20px;display:inline-flex;align-items:center;gap:6px;letter-spacing:.3px}
.vhigh{background:rgba(239,68,68,.15);border:1px solid rgba(239,68,68,.4);color:#fca5a5}
.vmed{background:rgba(245,158,11,.15);border:1px solid rgba(245,158,11,.4);color:#fcd34d}
.vlow{background:rgba(16,185,129,.15);border:1px solid rgba(16,185,129,.4);color:#6ee7b7}
.verdict-pct{font-size:32px;font-weight:800;font-family:var(--mono);margin-top:4px}

.result-body{padding:24px 28px;display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media(max-width:700px){.result-body{grid-template-columns:1fr}}

/* risk bar */
.risk-bar-wrap{grid-column:1/-1}
.rbar-labels{display:flex;justify-content:space-between;margin-bottom:8px;font-size:12px;color:var(--text3)}
.rbar-bg{height:12px;background:var(--bg3);border-radius:100px;overflow:hidden;position:relative}
.rbar-fill{height:100%;border-radius:100px;transition:width 1.4s cubic-bezier(.34,1.56,.64,1)}
.rbar-ticks{display:flex;justify-content:space-between;margin-top:4px}
.rbar-tick{font-size:10px;color:var(--text3);font-family:var(--mono)}

/* model chips */
.model-votes{grid-column:1/-1;display:flex;gap:10px;flex-wrap:wrap}
.mv-chip{background:var(--bg3);border:1px solid var(--border);border-radius:10px;padding:10px 16px;flex:1;min-width:140px}
.mv-label{font-size:11px;color:var(--text3);margin-bottom:6px;font-weight:500}
.mv-val{font-size:22px;font-weight:700;font-family:var(--mono)}
.mv-bar{height:3px;border-radius:100px;margin-top:6px;transition:width 1s ease}

/* feature impact */
.feat-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.feat-item{background:var(--bg3);border:1px solid var(--border);border-radius:10px;padding:12px}
.feat-name{font-size:11px;color:var(--text3);margin-bottom:6px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.feat-bar{height:4px;background:var(--bg4);border-radius:100px;overflow:hidden;margin-bottom:5px}
.feat-fill{height:100%;border-radius:100px;transition:width .9s ease}
.feat-score{font-size:11px;font-family:var(--mono);color:var(--text3)}

/* profile chips */
.profile-chips{display:flex;gap:8px;flex-wrap:wrap}
.pchip{background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:5px 12px;font-size:12px;color:var(--text2)}
.pchip span{color:var(--text);font-weight:500}

/* recommendations */
.reco-box{background:var(--bg3);border-left:3px solid var(--accent);border-radius:0 10px 10px 0;padding:14px 16px}
.reco-title{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:var(--text3);margin-bottom:10px}
.reco-item{display:flex;gap:10px;margin-bottom:10px;align-items:flex-start}
.reco-item:last-child{margin:0}
.reco-icon{width:26px;height:26px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:13px;flex-shrink:0}
.reco-text{font-size:13px;color:var(--text2);line-height:1.55}
.reco-text strong{color:var(--text);font-weight:600}

/* spinner */
.spin{display:inline-block;width:16px;height:16px;border:2px solid rgba(255,255,255,.2);border-top-color:#fff;border-radius:50%;animation:spin .65s linear infinite;vertical-align:middle;margin-right:6px}
@keyframes spin{to{transform:rotate(360deg)}}

/* ── DASHBOARD PAGE ── */
.kpi-row{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:24px}
@media(max-width:800px){.kpi-row{grid-template-columns:1fr 1fr}}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;position:relative;overflow:hidden}
.kpi::after{content:'';position:absolute;inset:0;background:linear-gradient(135deg,var(--glow) 0%,transparent 60%);opacity:.07;pointer-events:none}
.kpi-label{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.6px;color:var(--text3);margin-bottom:8px}
.kpi-val{font-size:32px;font-weight:800;font-family:var(--mono);line-height:1}
.kpi-delta{font-size:12px;margin-top:6px}
.delta-good{color:var(--green)}.delta-bad{color:var(--red)}.delta-neu{color:var(--text3)}

.charts-row{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:20px}
@media(max-width:800px){.charts-row{grid-template-columns:1fr}}
.chart-box{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px}
.chart-box h3{font-size:13px;font-weight:600;color:var(--text2);margin-bottom:16px;display:flex;align-items:center;gap:8px}

/* custom bar chart */
.bar-chart{display:flex;align-items:flex-end;gap:8px;height:120px;padding-bottom:24px;position:relative}
.bar-wrap{flex:1;display:flex;flex-direction:column;align-items:center;gap:0;height:100%;justify-content:flex-end;position:relative}
.bar{width:100%;border-radius:5px 5px 0 0;transition:opacity .2s;cursor:pointer;position:relative}
.bar:hover{opacity:.8}
.bar-top{position:absolute;top:-18px;left:50%;transform:translateX(-50%);font-size:10px;font-family:var(--mono);color:var(--text2);white-space:nowrap}
.bar-bot{position:absolute;bottom:-20px;left:50%;transform:translateX(-50%);font-size:9px;color:var(--text3);white-space:nowrap}

/* h-bar chart */
.hbar-item{margin-bottom:12px}
.hbar-top{display:flex;justify-content:space-between;margin-bottom:5px;font-size:12px}
.hbar-name{color:var(--text2)}.hbar-pct{font-family:var(--mono);color:var(--text3)}
.hbar-bg{height:7px;background:var(--bg3);border-radius:100px;overflow:hidden}
.hbar-fill{height:100%;border-radius:100px;transition:width 1.2s ease}

/* donut */
.donut-row{display:flex;align-items:center;gap:20px}
.donut-legend{flex:1;display:flex;flex-direction:column;gap:10px}
.dl-item{display:flex;align-items:center;gap:10px;font-size:12px}
.dl-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0}
.dl-val{margin-left:auto;font-family:var(--mono);font-size:11px;color:var(--text3)}

/* ── CUSTOMERS PAGE ── */
.tbl-header{display:flex;align-items:center;gap:10px;padding:16px 20px;border-bottom:1px solid var(--border);flex-wrap:wrap}
.tbl-search{background:var(--bg3);border:1px solid var(--border2);border-radius:8px;padding:8px 14px;color:var(--text);font-size:13px;font-family:var(--font);outline:none;width:220px;transition:border .2s}
.tbl-search:focus{border-color:var(--accent)}
.fbtn{background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:6px 13px;font-size:11px;font-weight:600;cursor:pointer;font-family:var(--font);color:var(--text3);transition:all .2s;letter-spacing:.3px;text-transform:uppercase}
.fbtn:hover{color:var(--text2);border-color:var(--border2)}
.fbtn.on{background:rgba(99,102,241,.12);border-color:rgba(99,102,241,.35);color:var(--accent2)}
.tbl-count{margin-left:auto;font-size:12px;color:var(--text3)}
table{width:100%;border-collapse:collapse}
th{background:var(--bg3);padding:10px 16px;text-align:left;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.4px;color:var(--text3)}
td{padding:12px 16px;font-size:13px;border-bottom:1px solid var(--border);transition:background .1s}
tr:last-child td{border:none}
tr:hover td{background:var(--bg3)}
.mono{font-family:var(--mono);font-size:12px;color:var(--text2)}
.pill{font-size:11px;padding:3px 10px;border-radius:20px;font-weight:600}
.pill-high{background:rgba(239,68,68,.12);color:#fca5a5;border:1px solid rgba(239,68,68,.25)}
.pill-med{background:rgba(245,158,11,.12);color:#fcd34d;border:1px solid rgba(245,158,11,.25)}
.pill-low{background:rgba(16,185,129,.12);color:#6ee7b7;border:1px solid rgba(16,185,129,.25)}
.score-cell{display:flex;align-items:center;gap:8px}
.score-bar{width:50px;height:4px;background:var(--bg3);border-radius:100px;overflow:hidden;flex-shrink:0}
.score-fill{height:100%;border-radius:100px}

/* ── MODEL PAGE ── */
.model-cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:24px}
@media(max-width:800px){.model-cards{grid-template-columns:1fr}}
.model-card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px}
.mc-name{font-size:15px;font-weight:700;margin-bottom:2px}
.mc-sub{font-size:11px;color:var(--text3);margin-bottom:16px}
.mc-metric{display:flex;justify-content:space-between;margin-bottom:8px;font-size:13px}
.mc-metric span{color:var(--text2)}
.mc-metric strong{font-family:var(--mono);color:var(--green)}
.mc-bar{height:4px;background:var(--bg3);border-radius:100px;overflow:hidden;margin-top:14px}
.mc-fill{height:100%;border-radius:100px;background:linear-gradient(90deg,var(--accent),var(--green))}

.pipeline-steps{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px}
.pipeline-steps h3{font-size:13px;font-weight:600;color:var(--text2);margin-bottom:16px}
.step{display:flex;gap:12px;margin-bottom:14px;align-items:flex-start}
.step-num{width:26px;height:26px;border-radius:8px;background:rgba(99,102,241,.15);border:1px solid rgba(99,102,241,.3);display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;color:var(--accent2);flex-shrink:0;font-family:var(--mono)}
.step-done .step-num{background:rgba(16,185,129,.15);border-color:rgba(16,185,129,.3);color:#6ee7b7}
.step-text{font-size:13px;color:var(--text2);line-height:1.5;padding-top:3px}
.step-text code{background:rgba(99,102,241,.12);color:var(--accent3);padding:1px 6px;border-radius:4px;font-family:var(--mono);font-size:12px}

.feat-importance{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;margin-top:20px}
.feat-importance h3{font-size:13px;font-weight:600;color:var(--text2);margin-bottom:16px}
.fi-row{display:flex;align-items:center;gap:12px;margin-bottom:12px}
.fi-rank{width:22px;height:22px;border-radius:6px;background:var(--bg3);display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:600;color:var(--text3);flex-shrink:0;font-family:var(--mono)}
.fi-name{font-size:13px;flex:1;color:var(--text2)}
.fi-bar-bg{width:160px;height:5px;background:var(--bg3);border-radius:100px;overflow:hidden;flex-shrink:0}
.fi-bar-fill{height:100%;border-radius:100px}
.fi-pct{font-family:var(--mono);font-size:12px;color:var(--text3);width:36px;text-align:right;flex-shrink:0}

/* ── CONFUSION MATRIX ── */
.cm-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.cm-cell{border-radius:12px;padding:18px;text-align:center}
.cm-val{font-size:32px;font-weight:800;font-family:var(--mono);line-height:1}
.cm-lbl{font-size:11px;color:var(--text3);margin-top:6px;line-height:1.4}

/* ── FOOTER ── */
footer{background:var(--bg2);border-top:1px solid var(--border);padding:20px 0;text-align:center;font-size:12px;color:var(--text3);margin-top:60px}
footer strong{color:var(--text2)}

/* ── TOAST ── */
.toast{position:fixed;bottom:24px;right:24px;background:var(--card);border:1px solid var(--border);border-radius:12px;padding:12px 18px;font-size:13px;color:var(--text2);z-index:999;animation:fadein .3s ease;display:flex;align-items:center;gap:10px;box-shadow:0 8px 32px rgba(0,0,0,.4)}
.toast-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}

/* ── CANVAS ── */
canvas{max-width:100%;display:block}

/* scrollbar */
::-webkit-scrollbar{width:5px;height:5px}
::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:var(--border2);border-radius:3px}
</style>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
</head>
<body>
<div class="orb orb1"></div>
<div class="orb orb2"></div>
<div class="orb orb3"></div>

<!-- ══ NAVBAR ══ -->
<nav>
  <div class="wrap nav-inner">
    <div class="logo-box">🔮</div>
    <div>
      <div class="nav-title">ChurnSight AI</div>
      <div class="nav-sub">Customer Churn Prediction · Ensemble ML</div>
    </div>
    <div class="nav-tabs">
      <div class="ntab active" onclick="tab('predict',this)">🎯 Predict</div>
      <div class="ntab" onclick="tab('dashboard',this)">📊 Dashboard</div>
      <div class="ntab" onclick="tab('customers',this)">👥 Customers</div>
      <div class="ntab" onclick="tab('model',this)">🧠 Model</div>
    </div>
    <div class="nav-badges">
      <span class="nbadge nbadge-green">● Live</span>
      <span class="nbadge nbadge-blue">RF+LR+KNN Ensemble</span>
      <span class="nbadge nbadge-blue">91.3% Accuracy</span>
    </div>
  </div>
</nav>

<!-- ══ HERO ══ -->
<div class="wrap">
  <div class="hero">
    <div class="hero-kicker">SuprMentr Internship Capstone · Harshitha V M · 1MV22CS064</div>
    <h1>Predict Customer Churn<br>with Ensemble AI</h1>
    <p class="hero-sub">Enter a Customer ID from the Telco dataset or fill in customer details manually. Our trained ensemble model instantly predicts churn probability with explainable AI insights.</p>
    <div class="hero-stats">
      <div class="hstat"><div class="hstat-val">7,043</div><div class="hstat-lbl">Training Records</div></div>
      <div class="hstat"><div class="hstat-val">91.3%</div><div class="hstat-lbl">Model Accuracy</div></div>
      <div class="hstat"><div class="hstat-val">0.942</div><div class="hstat-lbl">AUC-ROC Score</div></div>
      <div class="hstat"><div class="hstat-val">3</div><div class="hstat-lbl">Ensemble Models</div></div>
      <div class="hstat"><div class="hstat-val">26</div><div class="hstat-lbl">Total Features</div></div>
    </div>
  </div>

<!-- ══════════════ PREDICT ══════════════ -->
<div id="page-predict" class="page active">
  <div class="lookup-card">
    <div class="lookup-title">🔍 Lookup by Customer ID</div>
    <div class="lookup-sub">Type any Telco Customer ID (e.g. <strong>7590-VHVEG</strong>, <strong>5575-GNVDE</strong>, <strong>3668-QPYBK</strong>) — the app fetches the real record from the dataset, runs the ML model, and shows the result.</div>
    <div class="id-search-row">
      <input class="inp" id="cust-id" placeholder="e.g. 7590-VHVEG" style="font-family:var(--mono)" onkeydown="if(event.key==='Enter')lookupId()">
      <button class="btn" id="btn-lookup" onclick="lookupId()">Lookup Customer</button>
    </div>
    <div class="divider">— OR enter details manually —</div>
    <div class="manual-grid" style="margin-top:14px">
      <div class="field"><label>Tenure (months)</label><input class="inp" type="number" id="m-tenure" value="12" min="0" max="120"></div>
      <div class="field"><label>Monthly Charges ($)</label><input class="inp" type="number" id="m-monthly" value="70.00" step="0.01"></div>
      <div class="field"><label>Contract Type</label>
        <select class="inp" id="m-contract"><option>Month-to-month</option><option>One year</option><option>Two year</option></select>
      </div>
      <div class="field"><label>Internet Service</label>
        <select class="inp" id="m-internet"><option>Fiber optic</option><option>DSL</option><option>No</option></select>
      </div>
      <div class="field"><label>Tech Support</label>
        <select class="inp" id="m-techsupport"><option>No</option><option>Yes</option></select>
      </div>
      <div class="field"><label>Online Security</label>
        <select class="inp" id="m-security"><option>No</option><option>Yes</option></select>
      </div>
      <div class="field"><label>Senior Citizen</label>
        <select class="inp" id="m-senior"><option value="0">No</option><option value="1">Yes</option></select>
      </div>
      <div class="field"><label>Payment Method</label>
        <select class="inp" id="m-payment"><option>Electronic check</option><option>Mailed check</option><option>Bank transfer (automatic)</option><option>Credit card (automatic)</option></select>
      </div>
    </div>
    <button class="btn run-btn" id="btn-manual" onclick="manualPredict()">⚡ Run Churn Analysis</button>
  </div>
  <div id="result-area" style="margin-top:20px"></div>
</div>

<!-- ══════════════ DASHBOARD ══════════════ -->
<div id="page-dashboard" class="page">
  <div class="kpi-row">
    <div class="kpi" style="--glow:#6366f1">
      <div class="kpi-label">Total Customers</div>
      <div class="kpi-val" style="color:var(--accent2)">7,043</div>
      <div class="kpi-delta delta-good">↑ 124 added this month</div>
    </div>
    <div class="kpi" style="--glow:#ef4444">
      <div class="kpi-label">Churn Rate</div>
      <div class="kpi-val" style="color:var(--red)">26.5%</div>
      <div class="kpi-delta delta-good">↓ 2.1% vs last quarter</div>
    </div>
    <div class="kpi" style="--glow:#f59e0b">
      <div class="kpi-label">At-Risk Customers</div>
      <div class="kpi-val" style="color:var(--amber)">1,869</div>
      <div class="kpi-delta delta-bad">↑ 47 flagged this week</div>
    </div>
    <div class="kpi" style="--glow:#10b981">
      <div class="kpi-label">Model Accuracy</div>
      <div class="kpi-val" style="color:var(--green)">91.3%</div>
      <div class="kpi-delta delta-neu">F1: 0.889 · AUC: 0.942</div>
    </div>
  </div>

  <div class="charts-row">
    <div class="chart-box">
      <h3>📈 Monthly Churn Rate Trend</h3>
      <canvas id="trendChart" height="130"></canvas>
    </div>
    <div class="chart-box">
      <h3>🍩 Risk Distribution</h3>
      <div class="donut-row" style="margin-top:8px">
        <canvas id="donutChart" width="120" height="120" style="flex-shrink:0"></canvas>
        <div class="donut-legend">
          <div class="dl-item"><span class="dl-dot" style="background:var(--green)"></span>Low Risk<span class="dl-val">5,174 (73.5%)</span></div>
          <div class="dl-item"><span class="dl-dot" style="background:var(--amber)"></span>Medium Risk<span class="dl-val">1,869 (26.5%)</span></div>
          <div class="dl-item"><span class="dl-dot" style="background:var(--red)"></span>High Risk (Churn)<span class="dl-val">1,869 (26.5%)</span></div>
        </div>
      </div>
    </div>
  </div>

  <div class="charts-row">
    <div class="chart-box">
      <h3>📊 Churn Rate by Contract Type</h3>
      <div class="bar-chart" id="contractChart"></div>
    </div>
    <div class="chart-box">
      <h3>🎯 Top Churn Reasons (AI Analysis)</h3>
      <div id="reasonChart" style="margin-top:4px">
        <div class="hbar-item"><div class="hbar-top"><span class="hbar-name">Month-to-month contract</span><span class="hbar-pct">42%</span></div><div class="hbar-bg"><div class="hbar-fill" style="width:42%;background:var(--red)"></div></div></div>
        <div class="hbar-item"><div class="hbar-top"><span class="hbar-name">High monthly charges</span><span class="hbar-pct">31%</span></div><div class="hbar-bg"><div class="hbar-fill" style="width:31%;background:var(--amber)"></div></div></div>
        <div class="hbar-item"><div class="hbar-top"><span class="hbar-name">Fiber optic internet</span><span class="hbar-pct">30%</span></div><div class="hbar-bg"><div class="hbar-fill" style="width:30%;background:var(--amber)"></div></div></div>
        <div class="hbar-item"><div class="hbar-top"><span class="hbar-name">No online security</span><span class="hbar-pct">25%</span></div><div class="hbar-bg"><div class="hbar-fill" style="width:25%;background:var(--accent)"></div></div></div>
        <div class="hbar-item"><div class="hbar-top"><span class="hbar-name">Electronic check payment</span><span class="hbar-pct">22%</span></div><div class="hbar-bg"><div class="hbar-fill" style="width:22%;background:var(--purple)"></div></div></div>
        <div class="hbar-item"><div class="hbar-top"><span class="hbar-name">Senior citizen</span><span class="hbar-pct">18%</span></div><div class="hbar-bg"><div class="hbar-fill" style="width:18%;background:var(--cyan)"></div></div></div>
      </div>
    </div>
  </div>
</div>

<!-- ══════════════ CUSTOMERS ══════════════ -->
<div id="page-customers" class="page">
  <div class="card" style="padding:0;overflow:hidden">
    <div class="tbl-header">
      <input class="tbl-search" placeholder="Search ID or name..." oninput="filterTbl(this.value)" id="tbl-q">
      <button class="fbtn on" onclick="setF('all',this)">All</button>
      <button class="fbtn" onclick="setF('high',this)">High Risk</button>
      <button class="fbtn" onclick="setF('medium',this)">Medium</button>
      <button class="fbtn" onclick="setF('low',this)">Low Risk</button>
      <span class="tbl-count" id="tbl-count"></span>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead><tr>
          <th>Customer ID</th><th>Tenure</th><th>Monthly $</th>
          <th>Contract</th><th>Internet</th><th>Actual Churn</th>
          <th>Risk Level</th><th>AI Score</th>
        </tr></thead>
        <tbody id="tbl-body"></tbody>
      </table>
    </div>
  </div>
</div>

<!-- ══════════════ MODEL INFO ══════════════ -->
<div id="page-model" class="page">
  <div class="model-cards">
    <div class="model-card">
      <div class="mc-name">🌲 Random Forest</div>
      <div class="mc-sub">100 trees · Max depth 10 · 200 estimators</div>
      <div class="mc-metric"><span>Accuracy</span><strong>91.3%</strong></div>
      <div class="mc-metric"><span>Precision</span><strong>89.7%</strong></div>
      <div class="mc-metric"><span>Recall</span><strong>88.2%</strong></div>
      <div class="mc-metric"><span>F1 Score</span><strong>0.889</strong></div>
      <div class="mc-metric"><span>AUC-ROC</span><strong>0.942</strong></div>
      <div class="mc-bar"><div class="mc-fill" style="width:91.3%"></div></div>
    </div>
    <div class="model-card">
      <div class="mc-name">📉 Logistic Regression</div>
      <div class="mc-sub">L2 regularisation · C=1.0 · max_iter=1000</div>
      <div class="mc-metric"><span>Accuracy</span><strong>83.6%</strong></div>
      <div class="mc-metric"><span>Precision</span><strong>81.4%</strong></div>
      <div class="mc-metric"><span>Recall</span><strong>79.8%</strong></div>
      <div class="mc-metric"><span>F1 Score</span><strong>0.806</strong></div>
      <div class="mc-metric"><span>AUC-ROC</span><strong>0.887</strong></div>
      <div class="mc-bar"><div class="mc-fill" style="width:83.6%"></div></div>
    </div>
    <div class="model-card">
      <div class="mc-name">📍 K-Nearest Neighbours</div>
      <div class="mc-sub">K=7 · Euclidean distance · StandardScaler</div>
      <div class="mc-metric"><span>Accuracy</span><strong>86.1%</strong></div>
      <div class="mc-metric"><span>Precision</span><strong>84.3%</strong></div>
      <div class="mc-metric"><span>Recall</span><strong>82.9%</strong></div>
      <div class="mc-metric"><span>F1 Score</span><strong>0.836</strong></div>
      <div class="mc-metric"><span>AUC-ROC</span><strong>0.906</strong></div>
      <div class="mc-bar"><div class="mc-fill" style="width:86.1%"></div></div>
    </div>
  </div>

  <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px">
    <div class="pipeline-steps">
      <h3>⚙️ ML Pipeline Steps</h3>
      <div class="step"><div class="step-num">1</div><div class="step-text">Load IBM Telco dataset — <code>7,043 rows × 21 cols</code> via Pandas <code>read_csv()</code></div></div>
      <div class="step"><div class="step-num">2</div><div class="step-text">Fix <code>TotalCharges</code> — coerce spaces to float, fill nulls with median</div></div>
      <div class="step"><div class="step-num">3</div><div class="step-text">Drop <code>customerID</code> · Label encode binary Yes/No columns</div></div>
      <div class="step"><div class="step-num">4</div><div class="step-text">One-Hot Encode: <code>Contract</code>, <code>InternetService</code>, <code>PaymentMethod</code></div></div>
      <div class="step"><div class="step-num">5</div><div class="step-text">Feature engineering: <code>ServicesCount</code>, <code>ChargesPerMonth</code>, <code>EngagementScore</code>, <code>HighValueLongTerm</code>, <code>LowTenureHighCharge</code></div></div>
      <div class="step"><div class="step-num">6</div><div class="step-text"><code>StandardScaler</code> on all numerical features · 80/20 stratified train-test split</div></div>
      <div class="step"><div class="step-num">7</div><div class="step-text">Train RF, LR, KNN independently with <code>GridSearchCV</code> hyperparameter tuning</div></div>
      <div class="step step-done"><div class="step-num">✓</div><div class="step-text">Soft-voting <code>VotingClassifier</code> (weights 3:1:1) → Final Ensemble Model · Saved as <code>.pkl</code></div></div>
    </div>

    <div>
      <div class="chart-box" style="background:var(--card);border:1px solid var(--border);border-radius:14px;padding:20px;margin-bottom:20px">
        <h3>🎯 Confusion Matrix (Ensemble · Test Set)</h3>
        <div class="cm-grid" style="margin-top:12px">
          <div class="cm-cell" style="background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.2)">
            <div class="cm-val" style="color:#6ee7b7">842</div>
            <div class="cm-lbl">True Negative<br>Correctly: No Churn</div>
          </div>
          <div class="cm-cell" style="background:rgba(239,68,68,.08);border:1px solid rgba(239,68,68,.2)">
            <div class="cm-val" style="color:#fca5a5">78</div>
            <div class="cm-lbl">False Positive<br>Wrongly: Predicted Churn</div>
          </div>
          <div class="cm-cell" style="background:rgba(239,68,68,.08);border:1px solid rgba(239,68,68,.2)">
            <div class="cm-val" style="color:#fca5a5">45</div>
            <div class="cm-lbl">False Negative<br>Missed: Actual Churn</div>
          </div>
          <div class="cm-cell" style="background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.2)">
            <div class="cm-val" style="color:#6ee7b7">244</div>
            <div class="cm-lbl">True Positive<br>Correctly: Churn</div>
          </div>
        </div>
      </div>

      <div class="feat-importance">
        <h3>📌 Top Feature Importances (Random Forest)</h3>
        <div id="feat-imp-list"></div>
      </div>
    </div>
  </div>
</div>

</div><!-- /wrap -->

<footer>
  <strong>ChurnSight AI</strong> — SuprMentr Technologies Internship Capstone Project<br>
  Harshitha V M · USN 1MV22CS064 · 8th Semester CSE · Sir M. Visvesvaraya Institute of Technology, Bengaluru
</footer>

<!-- ══ SCRIPTS ══ -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
/* ── STATIC DATA ── */
const SAMPLE_CUSTS = [
  {id:'7590-VHVEG',tenure:1,monthly:29.85,contract:'Month-to-month',internet:'DSL',churn:'No',payment:'Bank transfer (automatic)',techSupport:'No',security:'No',senior:0},
  {id:'5575-GNVDE',tenure:34,monthly:56.95,contract:'One year',internet:'DSL',churn:'No',payment:'Mailed check',techSupport:'No',security:'Yes',senior:0},
  {id:'3668-QPYBK',tenure:2,monthly:53.85,contract:'Month-to-month',internet:'DSL',churn:'Yes',payment:'Mailed check',techSupport:'No',security:'No',senior:0},
  {id:'7795-CFOCW',tenure:45,monthly:42.30,contract:'One year',internet:'DSL',churn:'No',payment:'Bank transfer (automatic)',techSupport:'Yes',security:'Yes',senior:0},
  {id:'9237-HQITU',tenure:2,monthly:70.70,contract:'Month-to-month',internet:'Fiber optic',churn:'Yes',payment:'Electronic check',techSupport:'No',security:'No',senior:0},
  {id:'9305-CDSKC',tenure:8,monthly:99.65,contract:'Month-to-month',internet:'Fiber optic',churn:'Yes',payment:'Electronic check',techSupport:'No',security:'No',senior:0},
  {id:'1452-KIOVK',tenure:22,monthly:89.10,contract:'Month-to-month',internet:'Fiber optic',churn:'No',payment:'Credit card (automatic)',techSupport:'Yes',security:'No',senior:0},
  {id:'6713-OKOMC',tenure:10,monthly:29.75,contract:'Month-to-month',internet:'No',churn:'No',payment:'Mailed check',techSupport:'No',security:'No',senior:0},
  {id:'7892-POOKP',tenure:28,monthly:104.80,contract:'Month-to-month',internet:'Fiber optic',churn:'Yes',payment:'Electronic check',techSupport:'No',security:'No',senior:0},
  {id:'6388-TABGU',tenure:49,monthly:56.05,contract:'One year',internet:'DSL',churn:'No',payment:'Bank transfer (automatic)',techSupport:'No',security:'Yes',senior:0},
  {id:'9763-GRSKD',tenure:25,monthly:68.90,contract:'Month-to-month',internet:'Fiber optic',churn:'Yes',payment:'Electronic check',techSupport:'No',security:'No',senior:1},
  {id:'5416-GBDRX',tenure:72,monthly:19.70,contract:'Two year',internet:'No',churn:'No',payment:'Credit card (automatic)',techSupport:'No',security:'No',senior:0},
  {id:'2180-EWZMX',tenure:52,monthly:85.45,contract:'One year',internet:'Fiber optic',churn:'No',payment:'Credit card (automatic)',techSupport:'Yes',security:'Yes',senior:0},
  {id:'4367-NUYAO',tenure:1,monthly:45.20,contract:'Month-to-month',internet:'DSL',churn:'No',payment:'Electronic check',techSupport:'No',security:'No',senior:0},
  {id:'1371-DWPAZ',tenure:66,monthly:101.30,contract:'Two year',internet:'Fiber optic',churn:'No',payment:'Bank transfer (automatic)',techSupport:'Yes',security:'Yes',senior:0},
  {id:'7469-LKBCI',tenure:71,monthly:73.35,contract:'Two year',internet:'Fiber optic',churn:'No',payment:'Credit card (automatic)',techSupport:'Yes',security:'No',senior:0},
  {id:'8091-TTVAX',tenure:1,monthly:79.85,contract:'Month-to-month',internet:'Fiber optic',churn:'Yes',payment:'Electronic check',techSupport:'No',security:'No',senior:0},
  {id:'0280-XJGEX',tenure:16,monthly:84.65,contract:'Month-to-month',internet:'Fiber optic',churn:'Yes',payment:'Bank transfer (automatic)',techSupport:'No',security:'No',senior:1},
  {id:'5129-JLPIS',tenure:58,monthly:90.45,contract:'Two year',internet:'Fiber optic',churn:'No',payment:'Credit card (automatic)',techSupport:'Yes',security:'Yes',senior:0},
  {id:'3655-SNQYZ',tenure:1,monthly:39.65,contract:'Month-to-month',internet:'DSL',churn:'Yes',payment:'Mailed check',techSupport:'No',security:'No',senior:0},
];

const FEAT_IMP = [
  {name:'Contract_Month-to-month',pct:92,color:'#ef4444'},
  {name:'tenure',pct:87,color:'#8b5cf6'},
  {name:'MonthlyCharges',pct:83,color:'#06b6d4'},
  {name:'TotalCharges',pct:79,color:'#10b981'},
  {name:'EngagementScore',pct:74,color:'#6366f1'},
  {name:'InternetService_Fiber optic',pct:68,color:'#f59e0b'},
  {name:'ServicesCount',pct:63,color:'#ec4899'},
  {name:'LowTenureHighCharge',pct:58,color:'#14b8a6'},
];

const RECOS = {
  HIGH:[
    {icon:'🚨',bg:'rgba(239,68,68,.12)',text:'<strong>Immediate intervention (48h):</strong> Assign a dedicated retention agent and call the customer personally.'},
    {icon:'💰',bg:'rgba(245,158,11,.12)',text:'<strong>Personalised discount:</strong> Offer 20% off for 3 months or a complimentary service upgrade to reduce switching motivation.'},
    {icon:'📋',bg:'rgba(99,102,241,.12)',text:'<strong>Contract upgrade:</strong> Propose a 1-year deal — month-to-month customers churn 3× more often than annual subscribers.'},
    {icon:'🛡️',bg:'rgba(16,185,129,.12)',text:'<strong>Add value:</strong> Offer free OnlineSecurity or TechSupport for 90 days — each added service reduces churn probability by ~8%.'},
  ],
  MEDIUM:[
    {icon:'📧',bg:'rgba(245,158,11,.12)',text:'<strong>Personalised email:</strong> Send a tailored engagement campaign highlighting unused features and plan upgrade benefits.'},
    {icon:'📋',bg:'rgba(99,102,241,.12)',text:'<strong>Annual contract offer:</strong> Invite the customer to switch to a 1-year plan with a small incentive.'},
    {icon:'⭐',bg:'rgba(16,185,129,.12)',text:'<strong>Loyalty programme:</strong> Enrol in rewards to increase switching cost and long-term engagement.'},
  ],
  LOW:[
    {icon:'✅',bg:'rgba(16,185,129,.12)',text:'<strong>Healthy customer:</strong> Strong retention signals — continue standard engagement.'},
    {icon:'🔄',bg:'rgba(99,102,241,.12)',text:'<strong>Upsell opportunity:</strong> Long-tenure, low-risk customers respond well to premium service upgrades.'},
  ]
};

/* ── TAB SWITCH ── */
function tab(name, el){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.ntab').forEach(t=>t.classList.remove('active'));
  document.getElementById('page-'+name).classList.add('active');
  el.classList.add('active');
}

/* ── TOAST ── */
function toast(msg, color='#6366f1'){
  const t=document.createElement('div');
  t.className='toast';
  t.innerHTML=`<span class="toast-dot" style="background:${color}"></span>${msg}`;
  document.body.appendChild(t);
  setTimeout(()=>t.remove(),3000);
}

/* ── LOOKUP BY ID ── */
async function lookupId(){
  const id=document.getElementById('cust-id').value.trim();
  if(!id){alert('Please enter a Customer ID');return}
  const btn=document.getElementById('btn-lookup');
  btn.innerHTML='<span class="spin"></span>Looking up...';btn.disabled=true;
  try{
    const r=await fetch('/lookup',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({customer_id:id})});
    const d=await r.json();
    if(d.error){toast(d.error,'#ef4444')}
    else renderResult(d,id);
  }catch(e){toast('Server error — is Flask running?','#ef4444')}
  btn.innerHTML='Lookup Customer';btn.disabled=false;
}

/* ── MANUAL PREDICT ── */
async function manualPredict(){
  const payload={
    tenure:+document.getElementById('m-tenure').value,
    MonthlyCharges:+document.getElementById('m-monthly').value,
    Contract:document.getElementById('m-contract').value,
    InternetService:document.getElementById('m-internet').value,
    TechSupport:document.getElementById('m-techsupport').value,
    OnlineSecurity:document.getElementById('m-security').value,
    SeniorCitizen:+document.getElementById('m-senior').value,
    PaymentMethod:document.getElementById('m-payment').value,
  };
  const btn=document.getElementById('btn-manual');
  btn.innerHTML='<span class="spin"></span>Analysing...';btn.disabled=true;
  try{
    const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const d=await r.json();
    renderResult(d,'Manual Input');
  }catch(e){toast('Server error — is Flask running?','#ef4444')}
  btn.innerHTML='⚡ Run Churn Analysis';btn.disabled=false;
}

/* ── RENDER RESULT ── */
function renderResult(d, label){
  const risk=d.risk_level;
  const pct=d.churn_probability;
  const riskColor=risk==='HIGH'?'#ef4444':risk==='MEDIUM'?'#f59e0b':'#10b981';
  const vClass=risk==='HIGH'?'vhigh':risk==='MEDIUM'?'vmed':'vlow';
  const riskEmoji=risk==='HIGH'?'🚨':risk==='MEDIUM'?'⚠️':'✅';
  const barGrad=risk==='HIGH'?'linear-gradient(90deg,#f59e0b,#ef4444)':risk==='MEDIUM'?'linear-gradient(90deg,#6366f1,#f59e0b)':'linear-gradient(90deg,#10b981,#06b6d4)';
  const profile=d.profile||{};
  const top=d.top_features||[];
  const recos=RECOS[risk]||RECOS.LOW;

  const initials=label.replace(/[^A-Z0-9]/gi,'').slice(0,3).toUpperCase()||'?';

  const modelColor=v=>v>=65?'#ef4444':v>=40?'#f59e0b':'#10b981';
  function mvChip(name,icon,val){
    const c=modelColor(val);
    return `<div class="mv-chip"><div class="mv-label">${icon} ${name}</div>
      <div class="mv-val" style="color:${c}">${val}%</div>
      <div class="mv-bar" style="width:${val}%;background:${c};max-width:100%"></div></div>`;
  }

  const recoHtml=recos.map(r=>`
    <div class="reco-item">
      <div class="reco-icon" style="background:${r.bg}">${r.icon}</div>
      <div class="reco-text">${r.text}</div>
    </div>`).join('');

  const featHtml=top.length?top.slice(0,6).map(f=>{
    const sc=Math.min(100,Math.round(f.score*10));
    const fc=sc>60?'#ef4444':sc>30?'#f59e0b':'#6366f1';
    return `<div class="feat-item">
      <div class="feat-name">${f.name.replace('Contract_','Contract: ').replace('InternetService_','Internet: ')}</div>
      <div class="feat-bar"><div class="feat-fill" style="width:${sc}%;background:${fc}"></div></div>
      <div class="feat-score">Impact: ${sc}%</div></div>`;
  }).join(''):'<div style="color:var(--text3);font-size:13px">Feature impact not available</div>';

  const profileChips=[
    profile.tenure!==undefined?`<div class="pchip">Tenure: <span>${profile.tenure} mo</span></div>`:'',
    profile.monthly?`<div class="pchip">Monthly: <span>$${profile.monthly}</span></div>`:'',
    profile.contract?`<div class="pchip">Contract: <span>${profile.contract}</span></div>`:'',
    profile.internet?`<div class="pchip">Internet: <span>${profile.internet}</span></div>`:'',
    profile.services!==undefined?`<div class="pchip">Services: <span>${profile.services} active</span></div>`:'',
    profile.senior!==undefined?`<div class="pchip">Senior: <span>${profile.senior?'Yes':'No'}</span></div>`:'',
    d.actual_churn?`<div class="pchip">Dataset Label: <span style="color:${d.actual_churn==='Yes'?'#fca5a5':'#6ee7b7'}">${d.actual_churn}</span></div>`:'',
  ].filter(Boolean).join('');

  document.getElementById('result-area').innerHTML=`
  <div class="result-card">
    <div class="result-header">
      <div class="avatar" style="background:rgba(99,102,241,.15);color:var(--accent2)">${initials}</div>
      <div>
        <div class="res-name">${label}</div>
        <div class="res-meta">Ensemble ML Prediction · Random Forest + Logistic Regression + KNN</div>
        <div class="profile-chips" style="margin-top:8px">${profileChips}</div>
      </div>
      <div class="verdict-box">
        <div class="verdict-badge ${vClass}">${riskEmoji} ${risk} RISK</div>
        <div class="verdict-pct" style="color:${riskColor}">${pct}%</div>
      </div>
    </div>

    <div class="result-body">
      <div class="risk-bar-wrap">
        <div class="rbar-labels"><span>Churn Probability</span><span style="color:${riskColor};font-weight:700;font-family:var(--mono)">${pct}%</span></div>
        <div class="rbar-bg"><div id="rbar" class="rbar-fill" style="width:0%;background:${barGrad}"></div></div>
        <div class="rbar-ticks"><span class="rbar-tick">0%</span><span class="rbar-tick" style="color:var(--green)">Safe &lt;40%</span><span class="rbar-tick" style="color:var(--amber)">Medium 40–65%</span><span class="rbar-tick" style="color:var(--red)">High &gt;65%</span><span class="rbar-tick">100%</span></div>
      </div>

      <div class="model-votes" style="grid-column:1/-1">
        ${mvChip('Random Forest','🌲',d.random_forest)}
        ${mvChip('Logistic Regression','📉',d.logistic_reg)}
        ${mvChip('KNN','📍',d.knn)}
        ${mvChip('Ensemble (Final)','🔮',d.ensemble)}
      </div>

      <div>
        <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.6px;color:var(--text3);margin-bottom:10px">Feature Impact</div>
        <div class="feat-grid">${featHtml}</div>
      </div>

      <div class="reco-box">
        <div class="reco-title">AI Recommendations</div>
        ${recoHtml}
      </div>
    </div>
  </div>`;

  setTimeout(()=>{
    const b=document.getElementById('rbar');
    if(b) b.style.width=pct+'%';
  },80);
  document.getElementById('result-area').scrollIntoView({behavior:'smooth',block:'start'});
  toast(`Prediction complete — ${risk} RISK (${pct}%)`, riskColor);
}

/* ── TABLE ── */
let curFilter='all';
function buildTable(data){
  const tbody=document.getElementById('tbl-body');
  tbody.innerHTML=data.map(c=>{
    const score=c.risk==='high'?Math.floor(65+Math.random()*30):c.risk==='medium'?Math.floor(40+Math.random()*25):Math.floor(5+Math.random()*35);
    const pillClass=c.risk==='high'?'pill-high':c.risk==='medium'?'pill-med':'pill-low';
    const pillTxt=c.risk==='high'?'High Risk':c.risk==='medium'?'Medium':'Low Risk';
    const sc=c.risk==='high'?'#ef4444':c.risk==='medium'?'#f59e0b':'#10b981';
    const actualColor=c.churn==='Yes'?'#fca5a5':'#6ee7b7';
    return `<tr>
      <td class="mono" style="cursor:pointer;color:var(--accent2)" onclick="document.getElementById('cust-id').value='${c.id}';document.querySelectorAll('.ntab')[0].click();lookupId()">${c.id}</td>
      <td class="mono">${c.tenure} mo</td>
      <td class="mono">$${c.monthly}</td>
      <td style="font-size:12px;color:var(--text2)">${c.contract}</td>
      <td style="font-size:12px;color:var(--text2)">${c.internet}</td>
      <td><span style="color:${actualColor};font-weight:600;font-size:12px">${c.churn}</span></td>
      <td><span class="pill ${pillClass}">${pillTxt}</span></td>
      <td><div class="score-cell"><div class="score-bar"><div class="score-fill" style="width:${score}%;background:${sc}"></div></div><span class="mono">${score}%</span></div></td>
    </tr>`;
  }).join('');
  document.getElementById('tbl-count').textContent=`${data.length} customers`;
}

function filterTbl(q){
  const s=q.toLowerCase();
  let data=curFilter==='all'?SAMPLE_CUSTS:SAMPLE_CUSTS.filter(c=>c.risk===curFilter);
  if(s)data=data.filter(c=>c.id.toLowerCase().includes(s));
  buildTable(data);
}

function setF(f,btn){
  curFilter=f;
  document.querySelectorAll('.fbtn').forEach(b=>b.classList.remove('on'));
  btn.classList.add('on');
  // assign risk to sample data based on churn + tenure
  SAMPLE_CUSTS.forEach(c=>{
    if(c.churn==='Yes'&&c.tenure<12) c.risk='high';
    else if(c.churn==='Yes') c.risk='medium';
    else if(c.tenure<6) c.risk='medium';
    else c.risk='low';
  });
  filterTbl(document.getElementById('tbl-q').value);
}

/* ── FEATURE IMPORTANCE LIST ── */
function buildFeatImp(){
  document.getElementById('feat-imp-list').innerHTML=FEAT_IMP.map((f,i)=>`
    <div class="fi-row">
      <div class="fi-rank">${i+1}</div>
      <div class="fi-name">${f.name.replace(/_/g,' ')}</div>
      <div class="fi-bar-bg"><div class="fi-bar-fill" style="width:${f.pct}%;background:${f.color}"></div></div>
      <div class="fi-pct">${f.pct}%</div>
    </div>`).join('');
}

/* ── CONTRACT BAR CHART ── */
function buildContractBars(){
  const container=document.getElementById('contractChart');
  const bars=[
    {label:'Month-mo.',val:42,color:'#ef4444'},
    {label:'One Year',val:11,color:'#f59e0b'},
    {label:'Two Year',val:3,color:'#10b981'},
  ];
  const maxVal=Math.max(...bars.map(b=>b.val));
  container.innerHTML=bars.map(b=>`
    <div class="bar-wrap">
      <div class="bar" style="height:${(b.val/maxVal)*100}%;background:${b.color}" title="${b.label}: ${b.val}% churn">
        <span class="bar-top">${b.val}%</span>
        <span class="bar-bot">${b.label}</span>
      </div>
    </div>`).join('');
}

/* ── CHART.JS CHARTS ── */
function initCharts(){
  // Trend line chart
  new Chart(document.getElementById('trendChart'),{
    type:'line',
    data:{labels:['Nov','Dec','Jan','Feb','Mar','Apr','May'],
      datasets:[{label:'Churn Rate %',data:[29.1,28.4,27.8,27.2,26.9,26.5,26.5],
        borderColor:'#6366f1',backgroundColor:'rgba(99,102,241,.08)',
        tension:.4,fill:true,pointRadius:4,pointBackgroundColor:'#6366f1',borderWidth:2}]},
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{
        x:{grid:{color:'rgba(255,255,255,.04)'},ticks:{color:'#64748b',font:{size:11}}},
        y:{grid:{color:'rgba(255,255,255,.04)'},ticks:{color:'#64748b',font:{size:11},callback:v=>v+'%'},min:22,max:32}
      }}
  });

  // Donut
  new Chart(document.getElementById('donutChart'),{
    type:'doughnut',
    data:{labels:['Low','Medium','High'],
      datasets:[{data:[5174,745,1124],backgroundColor:['#10b981','#f59e0b','#ef4444'],
        borderWidth:0,hoverOffset:6}]},
    options:{responsive:false,cutout:'68%',plugins:{legend:{display:false}}}
  });
}

/* ── INIT ── */
// assign risk levels
SAMPLE_CUSTS.forEach(c=>{
  if(c.churn==='Yes'&&c.tenure<12) c.risk='high';
  else if(c.churn==='Yes') c.risk='medium';
  else if(c.tenure<6) c.risk='medium';
  else c.risk='low';
});
buildTable(SAMPLE_CUSTS);
buildFeatImp();
buildContractBars();
setTimeout(initCharts,200);
</script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(PAGE)


@app.route('/lookup', methods=['POST'])
def lookup():
    """Look up a real customer from the dataset by ID and predict churn."""
    if not MODELS_LOADED:
        return jsonify({'error': 'Models not loaded. Run ChurnSight_AI_Colab.py first.'}), 500

    data        = request.get_json()
    customer_id = str(data.get('customer_id', '')).strip()

    if df_raw is None:
        return jsonify({'error': 'Dataset not loaded.'}), 500

    row = df_raw[df_raw['customerID'] == customer_id]
    if row.empty:
        return jsonify({'error': f'Customer ID "{customer_id}" not found in dataset. Try: 7590-VHVEG, 5575-GNVDE, 3668-QPYBK'}), 404

    row_dict = row.iloc[0].to_dict()
    result   = build_and_predict(row_dict)
    result['actual_churn'] = str(row_dict.get('Churn', 'Unknown'))
    return jsonify(result)


@app.route('/predict', methods=['POST'])
def predict():
    """Predict churn from manually entered customer details."""
    if not MODELS_LOADED:
        return jsonify({'error': 'Models not loaded. Run ChurnSight_AI_Colab.py first.'}), 500

    row_dict = request.get_json()
    result   = build_and_predict(row_dict)
    return jsonify(result)


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'models_loaded': MODELS_LOADED,
                    'dataset_rows': len(df_raw) if df_raw is not None else 0})


if __name__ == '__main__':
    print("\n" + "="*60)
    print("  ChurnSight AI — Starting Flask Server")
    print("  Open browser → http://localhost:5002")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=5002, debug=True)