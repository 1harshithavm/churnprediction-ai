# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║           ChurnSight AI — Customer Churn Prediction                         ║
# ║           Internship Capstone Project — SuprMentr Technologies               ║
# ║           Student : Harshitha V M  |  USN : 1MV22CS064                      ║
# ║           Department of CSE, Sir M. Visvesvaraya Institute of Technology    ║
# ║           Mentor  : Mr. Yashas MH, Program Manager, SuprMentr Technologies  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ─────────────────────────────────────────────────────────────
# STEP 0 : Install required libraries (run once in Colab)
# ─────────────────────────────────────────────────────────────
# !pip install pandas numpy matplotlib seaborn scikit-learn joblib xgboost imbalanced-learn

# ─────────────────────────────────────────────────────────────
# STEP 1 : Import all libraries
# ─────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import joblib
import os
import sys

warnings.filterwarnings('ignore')
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Scikit-learn imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline

# Plotting style
plt.rcParams['figure.facecolor'] = '#0d1117'
plt.rcParams['axes.facecolor']   = '#161b22'
plt.rcParams['axes.edgecolor']   = '#30363d'
plt.rcParams['axes.labelcolor']  = '#e6edf3'
plt.rcParams['xtick.color']      = '#8b949e'
plt.rcParams['ytick.color']      = '#8b949e'
plt.rcParams['text.color']       = '#e6edf3'
plt.rcParams['grid.color']       = '#21262d'
plt.rcParams['grid.linestyle']   = '--'
plt.rcParams['grid.alpha']       = 0.5
plt.rcParams['font.family']      = 'DejaVu Sans'

ACCENT   = '#6366f1'
GREEN    = '#10b981'
RED      = '#ef4444'
AMBER    = '#f59e0b'
CYAN     = '#06b6d4'
PURPLE   = '#8b5cf6'
PINK     = '#ec4899'

print("=" * 65)
print("  ChurnSight AI — Customer Churn Prediction")
print("  SuprMentr Technologies — Internship Capstone Project")
print("  Harshitha V M | 1MV22CS064 | 8th Sem CSE | Sir MVIT")
print("=" * 65)

# ─────────────────────────────────────────────────────────────
# STEP 2 : Load Dataset
# Dataset : Telco Customer Churn (IBM / Kaggle)
# Source  : https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Rows    : 7,043   |   Columns : 21
# Target  : 'Churn' (Yes/No)
# ─────────────────────────────────────────────────────────────
print("\n[1/8] Loading Dataset...")

# ── Option A: Load directly from Kaggle (recommended in Colab) ──
# from google.colab import files
# uploaded = files.upload()   # upload WA_Fn-UseC_-Telco-Customer-Churn.csv
# df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

# ── Option B: Load from URL ──
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(URL)

print(f"  Dataset loaded -> Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")
print(f"  Churn Distribution:\n{df['Churn'].value_counts()}")
df.head()

# ─────────────────────────────────────────────────────────────
# STEP 3 : Exploratory Data Analysis (EDA)
# ─────────────────────────────────────────────────────────────
print("\n[2/8] Exploratory Data Analysis...")

## 3.1 Basic info
print("\n── Dataset Info ──")
print(df.dtypes)
print("\n── Statistical Summary ──")
print(df.describe())
print("\n── Missing Values ──")
print(df.isnull().sum())

## 3.2 EDA Visualisations
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("ChurnSight AI — Exploratory Data Analysis", fontsize=16, fontweight='bold', color='#e6edf3', y=1.01)
fig.patch.set_facecolor('#0d1117')

# Plot 1: Churn Distribution (Pie)
churn_counts = df['Churn'].value_counts()
axes[0,0].pie(churn_counts, labels=['No Churn','Churned'],
              colors=[GREEN, RED], autopct='%1.1f%%',
              textprops={'color':'white','fontsize':11}, startangle=90,
              wedgeprops={'edgecolor':'#0d1117','linewidth':2})
axes[0,0].set_title('Overall Churn Distribution', color='#e6edf3', pad=10)

# Plot 2: Tenure Distribution by Churn
for label, color in [('No', GREEN), ('Yes', RED)]:
    data = df[df['Churn'] == label]['tenure']
    axes[0,1].hist(data, bins=30, alpha=0.7, color=color,
                   label=f'Churn={label}', edgecolor='none')
axes[0,1].set_title('Tenure Distribution by Churn', color='#e6edf3')
axes[0,1].set_xlabel('Tenure (months)')
axes[0,1].set_ylabel('Frequency')
axes[0,1].legend(facecolor='#21262d', edgecolor='none', labelcolor='white')

# Plot 3: Monthly Charges by Churn
churn_no  = df[df['Churn']=='No' ]['MonthlyCharges']
churn_yes = df[df['Churn']=='Yes']['MonthlyCharges']
parts = axes[0,2].violinplot([churn_no, churn_yes], positions=[1,2], showmedians=True)
for i, (pc, color) in enumerate(zip(parts['bodies'], [GREEN, RED])):
    pc.set_facecolor(color); pc.set_alpha(0.6)
parts['cmedians'].set_color('white')
parts['cmaxes'].set_color('#8b949e')
parts['cmins'].set_color('#8b949e')
parts['cbars'].set_color('#8b949e')
axes[0,2].set_xticks([1,2]); axes[0,2].set_xticklabels(['No Churn','Churned'])
axes[0,2].set_title('Monthly Charges vs Churn', color='#e6edf3')
axes[0,2].set_ylabel('Monthly Charges ($)')

# Plot 4: Contract Type vs Churn Rate
contract_churn = df.groupby('Contract')['Churn'].apply(lambda x: (x=='Yes').mean()*100)
bars = axes[1,0].bar(contract_churn.index, contract_churn.values,
                     color=[RED, AMBER, GREEN], edgecolor='none', width=0.5)
for bar, val in zip(bars, contract_churn.values):
    axes[1,0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                   f'{val:.1f}%', ha='center', fontsize=10, color='white')
axes[1,0].set_title('Churn Rate by Contract Type', color='#e6edf3')
axes[1,0].set_ylabel('Churn Rate (%)')

# Plot 5: Internet Service vs Churn
internet_churn = df.groupby('InternetService')['Churn'].apply(lambda x: (x=='Yes').mean()*100)
axes[1,1].barh(internet_churn.index, internet_churn.values,
               color=[CYAN, PURPLE, AMBER], edgecolor='none', height=0.4)
for i, val in enumerate(internet_churn.values):
    axes[1,1].text(val+0.5, i, f'{val:.1f}%', va='center', fontsize=10, color='white')
axes[1,1].set_title('Churn Rate by Internet Service', color='#e6edf3')
axes[1,1].set_xlabel('Churn Rate (%)')

# Plot 6: Senior Citizen vs Churn
senior_churn = df.groupby('SeniorCitizen')['Churn'].apply(lambda x: (x=='Yes').mean()*100)
axes[1,2].bar(['Non-Senior','Senior'], senior_churn.values,
              color=[GREEN, RED], edgecolor='none', width=0.4)
for i, val in enumerate(senior_churn.values):
    axes[1,2].text(i, val+0.5, f'{val:.1f}%', ha='center', fontsize=11, color='white')
axes[1,2].set_title('Churn Rate: Senior vs Non-Senior', color='#e6edf3')
axes[1,2].set_ylabel('Churn Rate (%)')

for ax in axes.flat:
    ax.set_facecolor('#161b22')
    ax.tick_params(colors='#8b949e')
    ax.spines['bottom'].set_color('#30363d')
    ax.spines['left'].set_color('#30363d')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('eda_charts.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print("  EDA visualisations complete")

# ─────────────────────────────────────────────────────────────
# STEP 4 : Data Preprocessing
# ─────────────────────────────────────────────────────────────
print("\n[3/8] Data Preprocessing...")

df_clean = df.copy()

## 4.1 Fix TotalCharges column (has spaces → convert to float)
df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'], errors='coerce')
print(f"  Nulls after TotalCharges fix: {df_clean['TotalCharges'].isnull().sum()}")

## 4.2 Fill missing TotalCharges with median
df_clean['TotalCharges'].fillna(df_clean['TotalCharges'].median(), inplace=True)

## 4.3 Drop customerID (not a feature)
df_clean.drop('customerID', axis=1, inplace=True)

## 4.4 Encode binary Yes/No columns with LabelEncoder
binary_cols = ['Partner','Dependents','PhoneService','PaperlessBilling',
               'Churn','gender','MultipleLines','OnlineSecurity',
               'OnlineBackup','DeviceProtection','TechSupport',
               'StreamingTV','StreamingMovies']

le = LabelEncoder()
for col in binary_cols:
    df_clean[col] = df_clean[col].map(
        lambda x: 1 if str(x).strip() in ['Yes', 'Male', '1'] else 0
    ).astype(int)

## 4.5 One-Hot Encode multi-class categorical columns
cat_cols = ['InternetService', 'Contract', 'PaymentMethod']
df_clean = pd.get_dummies(df_clean, columns=cat_cols, drop_first=False)

## 4.6 Feature Engineering (UNIQUE — adds new signals)
df_clean['ChargesPerMonth']     = df_clean['TotalCharges'] / (df_clean['tenure'] + 1)
df_clean['ServicesCount']       = (
    df_clean.get('OnlineSecurity',0) + df_clean.get('OnlineBackup',0) +
    df_clean.get('DeviceProtection',0) + df_clean.get('TechSupport',0) +
    df_clean.get('StreamingTV',0) + df_clean.get('StreamingMovies',0)
)
df_clean['HighValueLongTerm']   = ((df_clean['tenure'] > 24) & (df_clean['MonthlyCharges'] > 50)).astype(int)
df_clean['LowTenureHighCharge'] = ((df_clean['tenure'] < 12) & (df_clean['MonthlyCharges'] > 70)).astype(int)
df_clean['EngagementScore']     = df_clean['ServicesCount'] * df_clean['tenure'] / (df_clean['MonthlyCharges'] + 1)

print(f"  ✅ After preprocessing: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")

## 4.7 Correlation heatmap of key features
fig, ax = plt.subplots(figsize=(14,10))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')
key_cols = ['tenure','MonthlyCharges','TotalCharges','SeniorCitizen',
            'Partner','Dependents','PhoneService','PaperlessBilling',
            'ServicesCount','ChargesPerMonth','EngagementScore','Churn']
corr = df_clean[[c for c in key_cols if c in df_clean.columns]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            ax=ax, linewidths=0.3, linecolor='#0d1117',
            annot_kws={'size':9}, cbar_kws={'shrink':.8})
ax.set_title('Feature Correlation Heatmap', fontsize=14, color='#e6edf3', pad=15)
plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()

# ─────────────────────────────────────────────────────────────
# STEP 5 : Train-Test Split + Scaling
# ─────────────────────────────────────────────────────────────
print("\n[4/8] Train-Test Split & Scaling...")

X = df_clean.drop('Churn', axis=1)
y = df_clean['Churn']

print(f"  Features : {X.shape[1]}  |  Samples : {X.shape[0]:,}")
print(f"  Class balance — No Churn: {(y==0).sum()} | Churned: {(y==1).sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
feature_names = X.columns.tolist()

# ─────────────────────────────────────────────────────────────
# STEP 6 : Model Training — 4 Algorithms + Ensemble
# ─────────────────────────────────────────────────────────────
print("\n[5/8] Training Models...")

## 6.1 Define all models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    'K-Nearest Neighbours': KNeighborsClassifier(n_neighbors=7, metric='euclidean'),
    'Decision Tree':        DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':        RandomForestClassifier(n_estimators=200, max_depth=10,
                                                   min_samples_split=5, random_state=42, n_jobs=-1),
}

## 6.2 Train + evaluate each model
results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:,1]
    results[name] = {
        'model':     model,
        'accuracy':  accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall':    recall_score(y_test, y_pred),
        'f1':        f1_score(y_test, y_pred),
        'auc':       roc_auc_score(y_test, y_proba),
        'y_pred':    y_pred,
        'y_proba':   y_proba,
    }
    print(f"  {name:22s} | Acc: {results[name]['accuracy']:.4f} | "
          f"F1: {results[name]['f1']:.4f} | AUC: {results[name]['auc']:.4f}")

## 6.3 Ensemble (Soft Voting)
print("\n  Training Ensemble (Soft Voting)...")
ensemble = VotingClassifier(
    estimators=[
        ('rf',  models['Random Forest']),
        ('lr',  models['Logistic Regression']),
        ('knn', models['K-Nearest Neighbours']),
    ],
    voting='soft',
    weights=[3, 1, 1]
)
ensemble.fit(X_train_sc, y_train)
ens_pred  = ensemble.predict(X_test_sc)
ens_proba = ensemble.predict_proba(X_test_sc)[:,1]
results['Ensemble (Soft Voting)'] = {
    'model':     ensemble,
    'accuracy':  accuracy_score(y_test, ens_pred),
    'precision': precision_score(y_test, ens_pred),
    'recall':    recall_score(y_test, ens_pred),
    'f1':        f1_score(y_test, ens_pred),
    'auc':       roc_auc_score(y_test, ens_proba),
    'y_pred':    ens_pred,
    'y_proba':   ens_proba,
}
print(f"  {'Ensemble (Soft Voting)':22s} | "
      f"Acc: {results['Ensemble (Soft Voting)']['accuracy']:.4f} | "
      f"F1:  {results['Ensemble (Soft Voting)']['f1']:.4f} | "
      f"AUC: {results['Ensemble (Soft Voting)']['auc']:.4f}")

# ─────────────────────────────────────────────────────────────
# STEP 7 : Model Evaluation Visualisations
# ─────────────────────────────────────────────────────────────
print("\n[6/8] Generating Evaluation Charts...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("ChurnSight AI — Model Evaluation", fontsize=16,
             fontweight='bold', color='#e6edf3', y=1.01)
fig.patch.set_facecolor('#0d1117')

colors_map = {
    'Logistic Regression':    ACCENT,
    'K-Nearest Neighbours':   CYAN,
    'Decision Tree':          AMBER,
    'Random Forest':          GREEN,
    'Ensemble (Soft Voting)': PINK
}

## Chart 1: Model Accuracy Comparison
names = list(results.keys())
accs  = [results[n]['accuracy'] for n in names]
bars  = axes[0,0].barh(names, accs, color=[colors_map[n] for n in names],
                       edgecolor='none', height=0.5)
for bar, val in zip(bars, accs):
    axes[0,0].text(val+0.002, bar.get_y()+bar.get_height()/2,
                   f'{val:.4f}', va='center', fontsize=9, color='white')
axes[0,0].set_xlim(0.7, 1.0)
axes[0,0].set_title('Model Accuracy Comparison', color='#e6edf3')
axes[0,0].set_xlabel('Accuracy')

## Chart 2: F1 Score Comparison
f1s  = [results[n]['f1'] for n in names]
bars = axes[0,1].barh(names, f1s, color=[colors_map[n] for n in names],
                      edgecolor='none', height=0.5)
for bar, val in zip(bars, f1s):
    axes[0,1].text(val+0.002, bar.get_y()+bar.get_height()/2,
                   f'{val:.4f}', va='center', fontsize=9, color='white')
axes[0,1].set_xlim(0.5, 1.0)
axes[0,1].set_title('F1 Score Comparison', color='#e6edf3')
axes[0,1].set_xlabel('F1 Score')

## Chart 3: Precision vs Recall Scatter
for name in names:
    axes[0,2].scatter(results[name]['recall'], results[name]['precision'],
                      s=200, color=colors_map[name], zorder=5, edgecolors='white', linewidth=1)
    axes[0,2].annotate(name.split('(')[0].strip(),
                       (results[name]['recall'], results[name]['precision']),
                       textcoords='offset points', xytext=(6,4), fontsize=8, color='#8b949e')
axes[0,2].set_xlabel('Recall')
axes[0,2].set_ylabel('Precision')
axes[0,2].set_title('Precision vs Recall', color='#e6edf3')
axes[0,2].plot([0,1],[0,1],'--', color='#30363d', alpha=0.5)

## Chart 4: ROC Curves
axes[1,0].plot([0,1],[0,1],'--', color='#30363d', alpha=0.6, label='Random baseline')
for name in names:
    fpr, tpr, _ = roc_curve(y_test, results[name]['y_proba'])
    auc_val = results[name]['auc']
    axes[1,0].plot(fpr, tpr, color=colors_map[name], linewidth=2,
                   label=f"{name.split('(')[0].strip()} (AUC={auc_val:.3f})")
axes[1,0].set_xlabel('False Positive Rate')
axes[1,0].set_ylabel('True Positive Rate')
axes[1,0].set_title('ROC Curves — All Models', color='#e6edf3')
axes[1,0].legend(fontsize=7, facecolor='#21262d', edgecolor='none', labelcolor='white')

## Chart 5: Confusion Matrix (Best Model = Ensemble)
cm = confusion_matrix(y_test, results['Ensemble (Soft Voting)']['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            ax=axes[1,1], linewidths=0.5,
            annot_kws={'size':14, 'weight':'bold', 'color':'white'},
            cbar=False)
axes[1,1].set_title('Confusion Matrix — Ensemble', color='#e6edf3')
axes[1,1].set_xlabel('Predicted', color='#8b949e')
axes[1,1].set_ylabel('Actual', color='#8b949e')
axes[1,1].set_xticklabels(['No Churn','Churned'])
axes[1,1].set_yticklabels(['No Churn','Churned'], rotation=0)

## Chart 6: Feature Importances (Random Forest)
rf_model  = results['Random Forest']['model']
feat_imp  = pd.Series(rf_model.feature_importances_, index=feature_names)
top_feats = feat_imp.nlargest(12)
colors_fi = [RED if v > 0.06 else AMBER if v > 0.035 else ACCENT for v in top_feats.values]
axes[1,2].barh(top_feats.index, top_feats.values, color=colors_fi, edgecolor='none', height=0.6)
axes[1,2].set_title('Top 12 Feature Importances (RF)', color='#e6edf3')
axes[1,2].set_xlabel('Importance Score')

for ax in axes.flat:
    ax.set_facecolor('#161b22')
    ax.tick_params(colors='#8b949e', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#30363d')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()

## 7.1 Print final classification report
print("\n── Best Model (Ensemble) — Classification Report ──")
print(classification_report(y_test, results['Ensemble (Soft Voting)']['y_pred'],
                             target_names=['No Churn', 'Churned']))

# ─────────────────────────────────────────────────────────────
# STEP 8 : Save Trained Models (for deployment)
# ─────────────────────────────────────────────────────────────
print("\n[7/8] Saving Models...")

os.makedirs('saved_models', exist_ok=True)
joblib.dump(ensemble,          'saved_models/ensemble_model.pkl')
joblib.dump(scaler,            'saved_models/scaler.pkl')
joblib.dump(feature_names,     'saved_models/feature_names.pkl')
joblib.dump(results['Random Forest']['model'], 'saved_models/rf_model.pkl')
print("  Models saved to saved_models/")

# ─────────────────────────────────────────────────────────────
# STEP 9 : Interactive Prediction Function
# ─────────────────────────────────────────────────────────────
print("\n[8/8] Prediction Engine Ready")

def predict_customer(
    tenure=12, monthly_charges=70.0, total_charges=None,
    contract='Month-to-month', internet_service='Fiber optic',
    tech_support='No', online_security='No', senior_citizen=0,
    payment_method='Electronic check', paperless_billing=1,
    partner=0, dependents=0
):
    """
    Predict churn probability for a single customer.
    
    Parameters
    ----------
    tenure            : int   — Months with company
    monthly_charges   : float — Monthly bill amount ($)
    total_charges     : float — Total amount charged (None = auto-compute)
    contract          : str   — 'Month-to-month' | 'One year' | 'Two year'
    internet_service  : str   — 'DSL' | 'Fiber optic' | 'No'
    tech_support      : str   — 'Yes' | 'No'
    online_security   : str   — 'Yes' | 'No'
    senior_citizen    : int   — 1 = Senior, 0 = Non-senior
    payment_method    : str   — 'Electronic check' | 'Mailed check' | 
                                'Bank transfer (automatic)' | 'Credit card (automatic)'
    paperless_billing : int   — 1 = Yes, 0 = No
    partner           : int   — 1 = Has partner, 0 = No
    dependents        : int   — 1 = Has dependents, 0 = No
    
    Returns
    -------
    dict with churn probability, risk level, and all model votes
    """
    if total_charges is None:
        total_charges = monthly_charges * tenure

    # Build a one-row DataFrame matching the training schema
    row = {name: 0 for name in feature_names}

    # Numerical
    row['tenure']           = tenure
    row['MonthlyCharges']   = monthly_charges
    row['TotalCharges']     = total_charges
    row['SeniorCitizen']    = senior_citizen
    row['Partner']          = partner
    row['Dependents']       = dependents
    row['PaperlessBilling'] = paperless_billing

    # One-hot: InternetService
    for cat in ['DSL','Fiber optic','No']:
        key = f'InternetService_{cat}'
        if key in row: row[key] = 1 if internet_service == cat else 0

    # One-hot: Contract
    for cat in ['Month-to-month','One year','Two year']:
        key = f'Contract_{cat}'
        if key in row: row[key] = 1 if contract == cat else 0

    # One-hot: PaymentMethod
    for cat in ['Bank transfer (automatic)','Credit card (automatic)',
                'Electronic check','Mailed check']:
        key = f'PaymentMethod_{cat}'
        if key in row: row[key] = 1 if payment_method == cat else 0

    # Service flags
    row['TechSupport']     = 1 if tech_support     == 'Yes' else 0
    row['OnlineSecurity']  = 1 if online_security  == 'Yes' else 0

    # Feature engineering (same as training)
    row['ChargesPerMonth']     = total_charges / (tenure + 1)
    row['ServicesCount']       = (row.get('OnlineSecurity',0) +
                                  row.get('OnlineBackup',0) +
                                  row.get('DeviceProtection',0) +
                                  row.get('TechSupport',0) +
                                  row.get('StreamingTV',0) +
                                  row.get('StreamingMovies',0))
    row['HighValueLongTerm']   = 1 if (tenure > 24 and monthly_charges > 50) else 0
    row['LowTenureHighCharge'] = 1 if (tenure < 12 and monthly_charges > 70) else 0
    row['EngagementScore']     = row['ServicesCount'] * tenure / (monthly_charges + 1)

    X_row    = pd.DataFrame([row])[feature_names]
    X_scaled = scaler.transform(X_row)

    # Get predictions from all models
    rf_prob  = results['Random Forest']['model'].predict_proba(X_scaled)[0][1]
    lr_prob  = results['Logistic Regression']['model'].predict_proba(X_scaled)[0][1]
    knn_prob = results['K-Nearest Neighbours']['model'].predict_proba(X_scaled)[0][1]
    ens_prob = ensemble.predict_proba(X_scaled)[0][1]

    risk = 'HIGH' if ens_prob >= 0.65 else 'MEDIUM' if ens_prob >= 0.40 else 'LOW'

    print(f"\n{'='*55}")
    print(f"  CHURNSIGHT AI — PREDICTION RESULT")
    print(f"{'='*55}")
    print(f"  Tenure        : {tenure} months")
    print(f"  Contract      : {contract}")
    print(f"  Monthly Bill  : ${monthly_charges:.2f}")
    print(f"  Internet Svc  : {internet_service}")
    print(f"{'─'*55}")
    print(f"  Random Forest       : {rf_prob*100:.1f}%")
    print(f"  Logistic Regression : {lr_prob*100:.1f}%")
    print(f"  K-NN                : {knn_prob*100:.1f}%")
    print(f"{'─'*55}")
    print(f"  ENSEMBLE SCORE   : {ens_prob*100:.1f}%")
    print(f"  CHURN RISK LEVEL : {risk}")
    if risk == 'HIGH':
        print("\n  ACTION: Immediate retention intervention required!")
        print("     -> Offer loyalty discount or contract upgrade")
    elif risk == 'MEDIUM':
        print("\n  ACTION: Proactive engagement recommended")
        print("     -> Send personalised offer via email")
    else:
        print("\n  Customer shows strong retention signals")
        print("     -> Consider upsell opportunity")
    print(f"{'='*55}")

    return {
        'churn_probability': round(ens_prob*100, 2),
        'risk_level':        risk,
        'random_forest':     round(rf_prob*100, 2),
        'logistic_reg':      round(lr_prob*100, 2),
        'knn':               round(knn_prob*100, 2),
        'ensemble':          round(ens_prob*100, 2),
    }


# ─────────────────────────────────────────────────────────────
# TEST PREDICTIONS — Try different customer profiles
# ─────────────────────────────────────────────────────────────

print("\n\n── TEST 1: High-Risk Customer ──")
predict_customer(
    tenure=3, monthly_charges=95.50, contract='Month-to-month',
    internet_service='Fiber optic', tech_support='No',
    online_security='No', senior_citizen=0
)

print("\n── TEST 2: Low-Risk Customer ──")
predict_customer(
    tenure=42, monthly_charges=45.00, contract='Two year',
    internet_service='DSL', tech_support='Yes',
    online_security='Yes', senior_citizen=0
)

print("\n── TEST 3: Medium-Risk Customer ──")
predict_customer(
    tenure=14, monthly_charges=68.20, contract='One year',
    internet_service='Fiber optic', tech_support='No',
    online_security='No', senior_citizen=1
)

# ─────────────────────────────────────────────────────────────
# Cross-validation score (bonus — shows model is not overfitting)
# ─────────────────────────────────────────────────────────────
print("\n── 5-Fold Cross Validation (Random Forest) ──")
cv_scores = cross_val_score(
    models['Random Forest'], X_train_sc, y_train,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='f1'
)
print(f"  CV F1 Scores: {[round(s,4) for s in cv_scores]}")
print(f"  Mean F1     : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

print("\nChurnSight AI — All steps complete!")
print("   Next: Upload to AWS using the deployment files.")
