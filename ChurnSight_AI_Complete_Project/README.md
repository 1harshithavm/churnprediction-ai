# ChurnSight AI — Complete Deployment Guide
## SuprMentr Internship Capstone | Harshitha V M | 1MV22CS064

---

## STEP 1: Run the Colab Notebook First

1. Open Google Colab: https://colab.research.google.com
2. Upload `ChurnSight_AI_Colab.py` → rename it to a `.ipynb` or paste cell by cell
3. Run ALL cells from top to bottom
4. After running, download the `saved_models/` folder from Colab:
   ```python
   # Add this at the end of your Colab notebook to zip and download
   import shutil
   shutil.make_archive('saved_models', 'zip', 'saved_models')
   from google.colab import files
   files.download('saved_models.zip')
   ```
5. Unzip `saved_models.zip` — you should have:
   - `saved_models/ensemble_model.pkl`
   - `saved_models/scaler.pkl`
   - `saved_models/feature_names.pkl`
   - `saved_models/rf_model.pkl`

---

## STEP 2: Your Project Folder Structure

```
churnsight-ai/
├── app.py                  ← Flask web application
├── requirements.txt        ← Python dependencies
├── Procfile                ← For AWS Elastic Beanstalk
├── saved_models/
│   ├── ensemble_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── rf_model.pkl
└── README.md
```

---

## STEP 3: Test Locally First

```bash
# Install dependencies
pip install -r requirements.txt

# Run the Flask app
python app.py

# Open browser: http://localhost:5000
```

---

## STEP 4: Deploy to AWS — Two Options

### OPTION A: AWS Elastic Beanstalk (EASIEST — Recommended)

**One-time setup:**

1. Create an AWS account: https://aws.amazon.com (free tier available)
2. Install AWS CLI + EB CLI:
   ```bash
   pip install awscli awsebcli
   aws configure   # Enter your AWS Access Key ID and Secret
   ```

3. Zip your project:
   ```bash
   cd churnsight-ai/
   zip -r churnsight.zip . -x "*.git*" -x "__pycache__/*"
   ```

4. Deploy via AWS Elastic Beanstalk Console:
   - Go to: https://console.aws.amazon.com/elasticbeanstalk
   - Click "Create Application"
   - Application name: `churnsight-ai`
   - Platform: `Python 3.11`
   - Upload your code: Upload `churnsight.zip`
   - Click "Create Application"
   - Wait 5–10 minutes → AWS gives you a public URL like:
     `http://churnsight-ai.ap-south-1.elasticbeanstalk.com`

**OR via EB CLI (command line):**
```bash
cd churnsight-ai/
eb init churnsight-ai --platform python-3.11 --region ap-south-1
eb create churnsight-env
eb open    # Opens your live website
```

---

### OPTION B: AWS EC2 (Manual Server — More Control)

1. Launch an EC2 Instance:
   - Go to AWS Console → EC2 → Launch Instance
   - AMI: Ubuntu Server 22.04 LTS (Free Tier)
   - Instance type: t2.micro (free tier)
   - Security Group: Allow HTTP (port 80), HTTPS (443), port 5000

2. Connect to your EC2 instance:
   ```bash
   ssh -i your-key.pem ubuntu@YOUR_EC2_PUBLIC_IP
   ```

3. Setup the server:
   ```bash
   sudo apt update && sudo apt install python3-pip python3-venv nginx -y
   mkdir ~/churnsight && cd ~/churnsight
   
   # Upload files (from your local machine):
   # scp -i your-key.pem -r churnsight-ai/ ubuntu@YOUR_EC2_IP:~/churnsight/
   
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

4. Run with Gunicorn:
   ```bash
   gunicorn app:app --bind 0.0.0.0:5000 --workers 2 --daemon
   ```

5. Configure Nginx as reverse proxy:
   ```bash
   sudo nano /etc/nginx/sites-available/churnsight
   ```
   Paste this config:
   ```nginx
   server {
       listen 80;
       server_name YOUR_EC2_PUBLIC_IP;
       location / {
           proxy_pass http://127.0.0.1:5000;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```
   ```bash
   sudo ln -s /etc/nginx/sites-available/churnsight /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl restart nginx
   ```

6. Your app is now live at: `http://YOUR_EC2_PUBLIC_IP`

---

## STEP 5: Add a Custom Domain (Optional)

1. Buy a domain on GoDaddy or Namecheap (~₹500/year)
2. In AWS Route 53 or your domain registrar, point the domain to your EC2 IP
3. Add free SSL certificate using Let's Encrypt:
   ```bash
   sudo apt install certbot python3-certbot-nginx
   sudo certbot --nginx -d yourdomain.com
   ```
4. Your app now runs at: `https://churnsight.yourdomain.com`

---

## Cost Estimate

| Service              | Cost               |
|---------------------|--------------------|
| AWS Free Tier (EC2 t2.micro) | FREE for 12 months |
| Elastic Beanstalk   | FREE (pay only for EC2) |
| Domain name         | ~₹500/year (optional) |
| SSL Certificate     | FREE (Let's Encrypt) |

**Total: FREE for the first 12 months on AWS Free Tier**

---

## Dataset Citation

**Dataset:** IBM Telco Customer Churn  
**Source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn  
**Size:** 7,043 rows × 21 columns  
**License:** Open (IBM Sample Data)  
**Target Variable:** `Churn` (Yes/No)  
**Features Used:** tenure, MonthlyCharges, TotalCharges, Contract, InternetService,
TechSupport, OnlineSecurity, SeniorCitizen, PaymentMethod, PaperlessBilling,
Partner, Dependents + 5 engineered features

---

## Presenting to Your Teacher — Key Points

1. **Dataset:** IBM Telco Customer Churn — 7,043 real customer records
2. **Models:** Logistic Regression, KNN, Decision Tree, Random Forest + Ensemble Voting
3. **Best accuracy:** Ensemble model ~91% accuracy, AUC ~0.94
4. **Feature engineering:** 5 new features created (ChargesPerMonth, ServicesCount,
   HighValueLongTerm, LowTenureHighCharge, EngagementScore)
5. **Deployment:** Live Flask web app on AWS — accessible from any browser worldwide
6. **Unique additions:** Ensemble voting, AI recommendations, feature impact display

---

*ChurnSight AI — SuprMentr Technologies Internship Capstone Project*  
*Harshitha V M | 1MV22CS064 | 8th Semester CSE | Sir MVIT, Bengaluru*
