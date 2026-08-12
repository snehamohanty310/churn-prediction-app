from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load('model/churn_model.pkl')
scaler = joblib.load('model/scaler.pkl')

TRAINING_COLUMNS = [
    'SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 'avg_monthly_spend', 'gender_Male', 'Partner_Yes', 'Dependents_Yes', 'PhoneService_Yes', 'MultipleLines_No phone service', 'MultipleLines_Yes', 'InternetService_Fiber optic', 'InternetService_No', 'OnlineSecurity_No internet service', 'OnlineSecurity_Yes', 'OnlineBackup_No internet service', 'OnlineBackup_Yes', 'DeviceProtection_No internet service', 'DeviceProtection_Yes', 'TechSupport_No internet service', 'TechSupport_Yes', 'StreamingTV_No internet service', 'StreamingTV_Yes', 'StreamingMovies_No internet service', 'StreamingMovies_Yes', 'Contract_One year', 'Contract_Two year', 'PaperlessBilling_Yes', 'PaymentMethod_Credit card (automatic)', 'PaymentMethod_Electronic check', 'PaymentMethod_Mailed check', 'tenure_group_1-2yr', 'tenure_group_2-4yr', 'tenure_group_4-5yr', 'tenure_group_5-6yr'
]

feature_importance = dict(zip(TRAINING_COLUMNS, model.feature_importances_))
top_global_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    tenure = float(request.form['tenure'])
    monthly_charges = float(request.form['MonthlyCharges'])
    total_charges = float(request.form['TotalCharges'])
    contract = request.form['Contract']
    internet = request.form['InternetService']
    payment = request.form['PaymentMethod']

    input_dict = {col: 0 for col in TRAINING_COLUMNS}
    input_dict['tenure'] = tenure
    input_dict['MonthlyCharges'] = monthly_charges
    input_dict['TotalCharges'] = total_charges
    input_dict['avg_monthly_spend'] = total_charges / (tenure + 1)

    if contract == 'One year':
        input_dict['Contract_One year'] = 1
    elif contract == 'Two year':
        input_dict['Contract_Two year'] = 1

    if internet == 'Fiber optic':
        input_dict['InternetService_Fiber optic'] = 1
    elif internet == 'No':
        input_dict['InternetService_No'] = 1

    payment_col = f'PaymentMethod_{payment}'
    if payment_col in input_dict:
        input_dict[payment_col] = 1

    input_df = pd.DataFrame([input_dict])[TRAINING_COLUMNS]
    input_scaled = scaler.transform(input_df)

    prediction = int(model.predict(input_scaled)[0])
    probability = round(model.predict_proba(input_scaled)[0][1] * 100, 2)
    bar_class = 'bg-danger' if prediction == 1 else 'bg-success'

    top_factors = []
    for feature, importance in top_global_features:
        value = input_dict.get(feature, 0)
        if value != 0:
            top_factors.append(f"{feature.replace('_', ' ')}: {value}")
    if not top_factors:
        top_factors = [f[0].replace('_', ' ') for f in top_global_features[:3]]

    return render_template(
        'result.html',
        prediction=prediction,
        probability=probability,
        top_factors=top_factors,
        bar_class=bar_class
    )


if __name__ == '__main__':
    app.run(debug=True)