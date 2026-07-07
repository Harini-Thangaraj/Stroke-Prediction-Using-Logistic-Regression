from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and scaler once
model = pickle.load(open("strokenew.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route('/')
@app.route('/index')
def index():
    return render_template("index.html")

@app.route('/predict')
def predict():
    return render_template("predict.html")

@app.route('/bmi')
def bmi():
    return render_template("bmi.html")

@app.route('/cta')
def cta():
    return render_template("cta.html")

@app.route('/counsel')
def counsel():
    return render_template("counsel.html")

@app.route('/predictAction', methods=['POST'])
def predictAction():
    # Get name
    name = request.form.get('name', 'User')

    # Numeric inputs
    try:
        age = float(request.form.get('age', 0))
        bmi = float(request.form.get('bmi', 0))
        avg_glucose_level = float(request.form.get('glucose', 0))
    except ValueError:
        return render_template("predict.html", a="Please enter valid numeric values for Age, BMI, and Glucose.")

    # Categorical mappings
    gender_map = {"Female": 0, "Male": 1, "Other": 2}
    married_map = {"not married": 0, "married": 1}
    residence_map = {"rural": 0, "urban": 1}
    work_map = {"privatejob": 0, "selfemp": 1, "govtemp": 2, "children": 3, "Never_worked": 4}
    smoke_map = {"non-smoker": 0, "formerly-smoked": 1, "smokes": 2, "Unknown": 3}
    yesno_map = {"nohypten": 0, "hypten": 1, "noheartdis": 0, "heartdis": 1}

    # Get form values safely
    gender = gender_map.get(request.form.get('gender'), 0)
    ever_married = married_map.get(request.form.get('maritalstatus'), 0)
    residence = residence_map.get(request.form.get('Residence'), 0)
    work_type = work_map.get(request.form.get('Worktype'), 0)
    smoking_status = smoke_map.get(request.form.get('Smoke'), 0)
    hypertension = yesno_map.get(request.form.get('Hypertension'), 0)
    heart_disease = yesno_map.get(request.form.get('Heartdisease'), 0)

    # Feature order must match model training
    features = np.array([[gender,
                          age,
                          hypertension,
                          heart_disease,
                          ever_married,
                          work_type,
                          residence,
                          avg_glucose_level,
                          bmi,
                          smoking_status]])

    # Scale features
    features_scaled = scaler.transform(features)

    # Predict probability
    probability = model.predict_proba(features_scaled)[0][1]

    # Threshold logic (adjust sensitivity here)
    threshold = 0.2  # 20%
    if probability >= threshold:
        result = f"{name}, you are at HIGH risk of stroke. Probability: {round(probability*100, 2)}%"
    else:
        result = f"{name}, you are at LOW risk of stroke. Probability: {round(probability*100, 2)}%"

    return render_template("predict.html", a=result)


if __name__ == "__main__":
    app.run(debug=True)