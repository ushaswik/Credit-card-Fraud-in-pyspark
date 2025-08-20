from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("fraud_model.pkl")   # trained on 5 features
scaler = joblib.load("scaler.pkl")       # fitted only on those 5 features

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    # Get all 5 inputs from the form and convert to float
    try:
        time = float(request.form['time'])
        amount = float(request.form['amount'])
        v1 = float(request.form['v1'])
        v2 = float(request.form['v2'])
        v3 = float(request.form['v3'])
    except ValueError:
        return render_template("index.html", prediction="❌ Invalid input. Please enter numeric values.")

    # Create input array and reshape for scaling
    input_data = np.array([[time, amount, v1, v2, v3]])

    # Apply scaling
    scaled_input = scaler.transform(input_data)

    # Predict
    prediction = model.predict(scaled_input)[0]
    result = "🚨 Fraud Detected!" if prediction == 1 else "✅ Transaction is Safe"

    return render_template("index.html", prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
