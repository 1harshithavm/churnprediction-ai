"""
ChurnSight AI — Flask Web Application
Deployment-ready for AWS Elastic Beanstalk / EC2
Harshitha V M | 1MV22CS064 | SuprMentr Internship Capstone
"""
from flask import Flask, request, jsonify, render_template_string
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')
try:
    ensemble      = joblib.load(os.path.join(MODEL_DIR, 'ensemble_model.pkl'))
    scaler        = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    feature_names = joblib.load(os.path.join(MODEL_DIR, 'feature_names.pkl'))
    rf_model      = joblib.load(os.path.join(MODEL_DIR, 'rf_model.pkl'))
    print("Models loaded successfully")
except Exception as e:
    print(f"Models not found: {e}. Run the Colab notebook first.")
    ensemble = scaler = feature_names = rf_model = None

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

def load_customer_dataset():
    try:
        df = pd.read_csv(DATA_URL)
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
        return df
    except Exception as e:
        print(f"Customer dataset failed to load: {e}")
        return pd.DataFrame()

df_customers = load_customer_dataset()

def prepare_customer_features(customer):
    row = {name: 0 for name in feature_names}
    row['tenure'] = int(customer['tenure'])
    row['MonthlyCharges'] = float(customer['MonthlyCharges'])
    row['TotalCharges'] = float(customer['TotalCharges'])
    row['SeniorCitizen'] = int(customer['SeniorCitizen'])
    for col in ['Partner','Dependents','PhoneService','PaperlessBilling',
               'OnlineSecurity','OnlineBackup','DeviceProtection',
               'TechSupport','StreamingTV','StreamingMovies']:
        row[col] = 1 if str(customer.get(col)).strip() == 'Yes' else 0
    for cat in ['Month-to-month', 'One year', 'Two year']:
        key = f'Contract_{cat}'
        if key in row:
            row[key] = 1 if customer['Contract'] == cat else 0
    for cat in ['DSL', 'Fiber optic', 'No']:
        key = f'InternetService_{cat}'
        if key in row:
            row[key] = 1 if customer['InternetService'] == cat else 0
    for cat in ['Bank transfer (automatic)', 'Credit card (automatic)',
                'Electronic check', 'Mailed check']:
        key = f'PaymentMethod_{cat}'
        if key in row:
            row[key] = 1 if customer['PaymentMethod'] == cat else 0
    row['ChargesPerMonth'] = row['TotalCharges'] / (row['tenure'] + 1)
    row['ServicesCount'] = sum(row.get(k, 0) for k in ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies'])
    row['HighValueLongTerm'] = 1 if (row['tenure'] > 24 and row['MonthlyCharges'] > 50) else 0
    row['LowTenureHighCharge'] = 1 if (row['tenure'] < 12 and row['MonthlyCharges'] > 70) else 0
    row['EngagementScore'] = row['ServicesCount'] * row['tenure'] / (row['MonthlyCharges'] + 1)
    return row

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChurnSight AI</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#0d1117;color:#e6edf3;font-family:'Segoe UI',sans-serif;min-height:100vh}
.header{background:#161b22;border-bottom:1px solid #30363d;padding:18px 32px;display:flex;align-items:center;gap:14px}
.logo{width:42px;height:42px;background:linear-gradient(135deg,#6366f1,#8b5cf6);border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:20px}
.header h1{font-size:20px;font-weight:700}.header p{font-size:12px;color:#8b949e;margin-top:2px}
.badge{margin-left:auto;background:rgba(99,102,241,.15);border:1px solid rgba(99,102,241,.4);color:#a5b4fc;font-size:11px;padding:4px 12px;border-radius:20px}
.main{max-width:760px;margin:40px auto;padding:0 20px}
.card{background:#161b22;border:1px solid #30363d;border-radius:14px;padding:28px;margin-bottom:24px}
h2{font-size:18px;font-weight:600;margin-bottom:6px}
.subtitle{font-size:13px;color:#8b949e;margin-bottom:24px;line-height:1.6}
.form-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.field{display:flex;flex-direction:column;gap:6px}
label{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.5px;color:#8b949e}
input,select{background:#21262d;border:1px solid #30363d;border-radius:8px;padding:10px 14px;color:#e6edf3;font-size:14px;font-family:'Segoe UI',sans-serif;outline:none;transition:border .2s}
input:focus,select:focus{border-color:#6366f1;box-shadow:0 0 0 3px rgba(99,102,241,.15)}
select option{background:#21262d}
.btn{width:100%;background:linear-gradient(135deg,#6366f1,#8b5cf6);border:none;border-radius:10px;padding:13px;color:#fff;font-size:15px;font-weight:600;cursor:pointer;margin-top:18px;transition:opacity .2s}
.btn:hover{opacity:.9}
#result{display:none}
.verdict{font-size:24px;font-weight:700;margin-bottom:4px}
.risk-high{color:#ef4444}.risk-medium{color:#f59e0b}.risk-low{color:#10b981}
.bar-bg{height:12px;background:#21262d;border-radius:100px;overflow:hidden;margin:16px 0}
.bar-fill{height:100%;border-radius:100px;transition:width 1.2s cubic-bezier(.34,1.56,.64,1)}
.chips{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:18px}
.chip{background:#21262d;border:1px solid #30363d;border-radius:8px;padding:6px 14px;font-size:13px}
.chip-dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
.reco{background:#21262d;border-radius:10px;padding:14px 18px;margin-top:6px}
.reco p{font-size:13px;color:#8b949e;line-height:1.7;margin-bottom:6px}
.reco p:last-child{margin:0}
.credit{text-align:center;font-size:12px;color:#8b949e;margin-top:30px;padding-bottom:30px}
</style>
</head>
<body>
<div class="header">
  <div class="logo">🔮</div>
  <div><h1>ChurnSight AI</h1><p>Customer Churn Prediction · Ensemble ML</p></div>
  <div class="badge">Live on AWS</div>
</div>
<div class="main">
  <div class="card">
    <h2>Lookup Churn by Customer ID</h2>
    <p class="subtitle">Enter a customer ID from the Telco dataset. The app will fetch the record, compute the churn probability, and display the dataset churn label.</p>
    <form onsubmit="predict(event)">
      <div class="form-grid">
        <div class="field" style="grid-column:1/-1"><label>Customer ID</label><input type="text" id="customer_id" placeholder="e.g. 7590-VHVEG" required></div>
      </div>
      <button type="submit" class="btn">Lookup Churn</button>
    </form>
  </div>
  <div class="card" id="result">
    <div id="verdict-text" class="verdict"></div>
    <div id="ensemble-score" style="font-size:13px;color:#8b949e;margin-bottom:12px"></div>
    <div class="bar-bg"><div id="bar-fill" class="bar-fill" style="width:0%"></div></div>
    <div class="chips" id="chips"></div>
    <div class="reco" id="reco"></div>
  </div>
  <div class="credit">ChurnSight AI · SuprMentr Technologies Internship Capstone<br>Harshitha V M · 1MV22CS064 · 8th Sem CSE · Sir MVIT, Bengaluru</div>
</div>
<script>
async function predict(e){
  e.preventDefault();
  const customerId = document.getElementById('customer_id').value.trim();
  const res = await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({customer_id:customerId})});
  const data = await res.json();
  document.getElementById('result').style.display = 'block';
  if (!res.ok) {
    document.getElementById('verdict-text').innerHTML = `<span class="risk-medium">${data.error || 'Customer not found'}</span>`;
    document.getElementById('ensemble-score').textContent = '';
    document.getElementById('bar-fill').style.width = '0%';
    document.getElementById('chips').innerHTML = '';
    document.getElementById('reco').innerHTML = '';
    return;
  }
  const riskClass = data.risk_level==='HIGH'?'risk-high':data.risk_level==='MEDIUM'?'risk-medium':'risk-low';
  const riskEmoji = data.risk_level==='HIGH'?'🚨':data.risk_level==='MEDIUM'?'⚠️':'✅';
  document.getElementById('verdict-text').innerHTML = `<span class="${riskClass}">${riskEmoji} ${data.risk_level} CHURN RISK — ${data.churn_probability}%</span>`;
  document.getElementById('ensemble-score').textContent = `Predicted churn probability: ${data.churn_probability}%`;
  const barColor = data.risk_level==='HIGH'?'linear-gradient(90deg,#f59e0b,#ef4444)':data.risk_level==='MEDIUM'?'linear-gradient(90deg,#6366f1,#f59e0b)':'linear-gradient(90deg,#10b981,#06b6d4)';
  const bf = document.getElementById('bar-fill'); bf.style.background = barColor; bf.style.width = '0%';
  setTimeout(()=>bf.style.width = Math.min(data.churn_probability,100) + '%', 100);
  document.getElementById('chips').innerHTML = `
    <div class="chip"><span class="chip-dot" style="background:${data.actual_churn==='Yes'?'#ef4444':'#10b981'}"></span>Dataset churn: ${data.actual_churn}</div>
    <div class="chip"><span class="chip-dot" style="background:#6366f1"></span>Contract: ${data.contract}</div>
    <div class="chip"><span class="chip-dot" style="background:#8b5cf6"></span>Internet: ${data.internet_service}</div>
    <div class="chip"><span class="chip-dot" style="background:#22c55e"></span>Payment: ${data.payment_method}</div>
    <div class="chip"><span class="chip-dot" style="background:${data.tech_support==='Yes'?'#10b981':'#8b949e'}"></span>Tech Support: ${data.tech_support}</div>
    <div class="chip"><span class="chip-dot" style="background:${data.online_security==='Yes'?'#10b981':'#8b949e'}"></span>Online Security: ${data.online_security}</div>
  `;
  const recos = {
    HIGH: `<p><strong>Immediate intervention required.</strong> Contact this customer as soon as possible.</p><p>Offer a retention discount or service upgrade.</p>`,
    MEDIUM: `<p><strong>Proactive engagement recommended.</strong> Send a personalised message with a plan review.</p>`,
    LOW: `<p><strong>Customer appears stable.</strong> Maintain current engagement and consider upsell.</p>`
  };
  document.getElementById('reco').innerHTML = recos[data.risk_level];
  document.getElementById('result').scrollIntoView({behavior:'smooth'});
}
</script>
</body>
</html>"""

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict():
    if ensemble is None:
        return jsonify({'error': 'Model not loaded. Run the Colab notebook first.'}), 500
    data = request.get_json() or {}
    customer_id = str(data.get('customer_id', '')).strip()
    if not customer_id:
        return jsonify({'error': 'customer_id is required.'}), 400
    if df_customers.empty:
        return jsonify({'error': 'Customer dataset is unavailable.'}), 500
    customer = df_customers[df_customers['customerID'] == customer_id]
    if customer.empty:
        return jsonify({'error': 'Customer ID not found in dataset.'}), 404
    customer = customer.iloc[0]
    row = prepare_customer_features(customer)
    X_row = pd.DataFrame([row])[feature_names]
    X_scaled = scaler.transform(X_row)
    rf_prob = float(rf_model.predict_proba(X_scaled)[0][1])
    ens_prob = float(ensemble.predict_proba(X_scaled)[0][1])
    risk = 'HIGH' if ens_prob >= 0.65 else 'MEDIUM' if ens_prob >= 0.40 else 'LOW'
    return jsonify({
        'customer_id': customer_id,
        'actual_churn': 'Yes' if str(customer['Churn']).strip() == 'Yes' else 'No',
        'contract': customer['Contract'],
        'internet_service': customer['InternetService'],
        'payment_method': customer['PaymentMethod'],
        'tech_support': customer['TechSupport'],
        'online_security': customer['OnlineSecurity'],
        'paperless_billing': customer['PaperlessBilling'],
        'senior_citizen': 'Yes' if int(customer['SeniorCitizen']) == 1 else 'No',
        'tenure': int(customer['tenure']),
        'monthly_charges': float(customer['MonthlyCharges']),
        'churn_probability': round(ens_prob*100, 1),
        'risk_level': risk,
        'random_forest': round(rf_prob*100, 1),
        'ensemble': round(ens_prob*100, 1),
    })

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': ensemble is not None})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
