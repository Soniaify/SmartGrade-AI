from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load trained models
grade_model = pickle.load(open("grade_model.pkl", "rb"))
risk_model = pickle.load(open("risk_model.pkl", "rb"))

# Load model metrics
try:
    with open("model_metrics.txt", "r") as f:
        metrics = f.readlines()
except:
    metrics = ["Metrics file not found"]

# Risk label converter
def get_risk_label(risk_code):
    if risk_code == 0:
        return "Low Risk"
    elif risk_code == 1:
        return "Medium Risk"
    else:
        return "High Risk"

# Score interpretation
def interpret_score(score):
    if score >= 85:
        return "Excellent Performance"
    elif score >= 70:
        return "Good Performance"
    elif score >= 50:
        return "Average Performance"
    else:
        return "Critical Performance"

# Smart recommendation engine
def generate_recommendations(data, predicted_score):

    attendance, study_hours, assignment_avg, midterm_score, sleep_hours, participation = data

    recommendations = []

    if attendance < 60:
        recommendations.append("⚠ Attendance is low. Attend classes consistently.")

    if study_hours < 10:
        recommendations.append("📚 Increase weekly study hours to at least 15–20 hours.")

    if assignment_avg < 60:
        recommendations.append("📝 Focus on improving assignment submissions.")

    if midterm_score < 50:
        recommendations.append("📖 Revise core concepts and practice past questions.")

    if sleep_hours < 5:
        recommendations.append("😴 Improve sleep quality for better concentration.")

    if participation < 3:
        recommendations.append("🙋 Participate more actively in class discussions.")

    if predicted_score >= 85:
        recommendations.append("🏆 Outstanding performance. Maintain your consistency!")

    if not recommendations:
        recommendations.append("👍 Overall performance is stable. Minor improvements can boost results.")

    return recommendations

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predictor")
def predictor():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    attendance = float(request.form["attendance"])
    study_hours = float(request.form["study_hours"])
    assignment_avg = float(request.form["assignment_avg"])
    midterm_score = float(request.form["midterm_score"])
    sleep_hours = float(request.form["sleep_hours"])
    participation = float(request.form["participation"])

    # Input validation
    if not (0 <= attendance <= 100):
        return "Invalid attendance value."

    if not (0 <= assignment_avg <= 100):
        return "Invalid assignment value."

    if not (0 <= midterm_score <= 100):
        return "Invalid midterm score."

    features = np.array([[attendance, study_hours, assignment_avg,
                          midterm_score, sleep_hours, participation]])

    # AI predictions
    predicted_grade = grade_model.predict(features)[0]
    risk_code = risk_model.predict(features)[0]

    risk_label = get_risk_label(risk_code)
    interpretation = interpret_score(predicted_grade)

    # Simple confidence indicator
    confidence = round(100 - abs(predicted_grade - np.mean(predicted_grade)) * 0.5, 2)
    confidence = max(75, min(confidence, 99))

    recommendations = generate_recommendations(
        [attendance, study_hours, assignment_avg, midterm_score, sleep_hours, participation],
        predicted_grade
    )

    return render_template(
        "result.html",
        predicted_grade=round(predicted_grade, 2),
        risk_label=risk_label,
        interpretation=interpretation,
        confidence=confidence,
        recommendations=recommendations,
        metrics=metrics,
        input_data=[attendance, study_hours, assignment_avg,
                    midterm_score, sleep_hours, participation]
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))