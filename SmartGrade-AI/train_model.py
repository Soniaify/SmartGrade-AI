import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score

# Load dataset
data = pd.read_csv("student_data.csv")

X = data.drop("final_grade", axis=1)
y = data["final_grade"]

# Train regression model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
reg_model.fit(X_train, y_train)

y_pred = reg_model.predict(X_test)
print("Regression MSE:", mean_squared_error(y_test, y_pred))

# Risk Classification
def classify_risk(score):
    if score >= 70:
        return 0  # Low Risk
    elif score >= 50:
        return 1  # Medium Risk
    else:
        return 2  # High Risk

risk_labels = y.apply(classify_risk)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, risk_labels, test_size=0.2, random_state=42)

clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
clf_model.fit(X_train_c, y_train_c)

y_pred_c = clf_model.predict(X_test_c)
print("Classification Accuracy:", accuracy_score(y_test_c, y_pred_c))

with open("model_metrics.txt", "w") as f:
    f.write(f"Regression MSE: {mean_squared_error(y_test, y_pred)}\n")
    f.write(f"Classification Accuracy: {accuracy_score(y_test_c, y_pred_c)}\n")

# Save models
pickle.dump(reg_model, open("grade_model.pkl", "wb"))
pickle.dump(clf_model, open("risk_model.pkl", "wb"))

print("Models saved successfully!")