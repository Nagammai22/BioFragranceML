import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
df = pd.read_csv("data.csv")

# Features and label
X = df[["HeartRate", "Temperature", "SystolicBP", "DiastolicBP"]]
y = df["Scent"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model trained with accuracy: {accuracy*100:.2f}%")

# Save model
joblib.dump(model, "scent_model.pkl")
print("Model saved as scent_model.pkl")
