import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load processed dataset
df = pd.read_csv("data/processed/processed_crop_data.csv")

# Separate features and target
X = df.drop("label", axis=1)
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Configure MLflow
mlflow.set_experiment("Crop_Prediction_Experiment")

# Scale features for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def train_and_log(model, model_name, X_train_data, X_test_data):
    with mlflow.start_run(run_name=model_name):

        # Train model
        model.fit(X_train_data, y_train)

        # Predict and evaluate
        predictions = model.predict(X_test_data)
        accuracy = accuracy_score(y_test, predictions)

        # Log parameters and metrics
        mlflow.log_param("model_name", model_name)
        mlflow.log_metric("accuracy", accuracy)

        # Log trained model
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model"
        )
        if model_name == "Random Forest":
            import os
            import joblib

            os.makedirs("models", exist_ok=True)
            joblib.dump(model, "models/random_forest_model.pkl")

        print(f"{model_name} Accuracy: {accuracy:.4f}")


# Train and track Random Forest
train_and_log(
    RandomForestClassifier(random_state=42),
    "Random Forest",
    X_train,
    X_test
)

# Train and track Logistic Regression
train_and_log(
    LogisticRegression(max_iter=1000),
    "Logistic Regression",
    X_train_scaled,
    X_test_scaled
)

# Train and track Decision Tree
train_and_log(
    DecisionTreeClassifier(random_state=42),
    "Decision Tree",
    X_train,
    X_test
)