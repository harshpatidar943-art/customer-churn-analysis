# Customer Churn Analysis
Predicts which telecom customers are likely to leave, with a SQL-backed KPI dashboard.
**Live Demo:** https://customer-churn-analysis-8snjtuz2shhpxksdevyuqp.streamlit.app/
**Data:** IBM Telco Customer Churn sample dataset (7,043 customers).
**Stack:** Python, SQL (SQLite), Pandas, Scikit-learn, Streamlit.

## Results
Compared Logistic Regression, Random Forest and Gradient Boosting with 5-fold CV.
Gradient Boosting (held-out 20% test set): ROC-AUC 0.843, accuracy 80.3%, precision 66.6%, recall 51.6%.
Overall churn rate: 26.5%.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py
