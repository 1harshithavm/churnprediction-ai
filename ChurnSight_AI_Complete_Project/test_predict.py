import pandas as pd
import urllib.request
import json

url = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
df = pd.read_csv(url)
customer_id = df.loc[0, 'customerID']
print('SAMPLE_ID', customer_id)
req = urllib.request.Request(
    'http://127.0.0.1:5000/predict',
    data=json.dumps({'customer_id': customer_id}).encode('utf-8'),
    headers={'Content-Type': 'application/json'}
)
with urllib.request.urlopen(req) as u:
    print('STATUS', u.status)
    print(u.read().decode('utf-8'))
