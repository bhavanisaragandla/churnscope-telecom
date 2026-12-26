# 📞 ChurnScope: Telecom Customer Churn Analytics

An interactive Streamlit dashboard for exploring churn across 243,553 telecom customers.

**🔗 Live app:** https://churnscope-telecom-ajvsz2hmx7az7ot3uppq6o.streamlit.app/

## Business Problem
No-Churn Telecom wants to understand why customers leave, score their churn risk and flag customers for retention campaigns.

## Features
- **Overview:** churn rate by telecom partner and state
- **Customer lookup:** risk score and churn flag by customer ID
- **Try the model:** score a customer profile from 0 to 100
- **Model findings:** results and limitations

## Tech Stack
Python, pandas, scikit-learn, LightGBM, XGBoost (model comparison), Streamlit

## Approach
1. Loaded 243,553 rows and 14 columns from a MySQL database
2. Replaced negative usage values with 0, removed identifiers and created `tenure_days`
3. Compared 8 models, including a dummy baseline
4. Used cross-validation, hyperparameter tuning and a confidence interval
5. Tested the pipeline with an artificial signal

## Results
| Check | Result |
|---|---|
| Churn rate | About 20% |
| Test ROC-AUC (tuned LightGBM) | About 0.50 |
| ROC-AUC with artificial signal | About 0.76 |

The models perform no better than random guessing. The pipeline test indicates that the available features carry almost no information about churn, so **the scores should not be used for real decisions**.

The app's scores come from the untuned LightGBM model.

## Next Steps
Collect complaint, support call, billing, plan and network quality data, then retrain and evaluate the model.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
```
app.py              Streamlit dashboard
data.csv.gz         Customer data with scores
model.txt           Trained LightGBM model
prepare.py          Creates the data and model files (needs the source CSVs)
requirements.txt    Python packages
packages.txt        System packages
```

## Author
Bhavani, B.Tech Computer Science and Engineering student
