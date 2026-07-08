import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from zenml import pipeline, step

# ==========================================
# STEP 1: DATA INGESTION & PROCESSING
# ==========================================
@step
def ingest_and_clean_data() -> pd.DataFrame:
    """Ingests historical customer service and behavior data."""
    # Simulating your customer satisfaction dataset structure
    np.random.seed(42)
    data_size = 1000
    data = {
        "support_tickets": np.random.randint(0, 10, size=data_size),
        "days_active": np.random.randint(1, 365, size=data_size),
        "monthly_spend": np.random.uniform(10, 500, size=data_size),
        "plan_type": np.random.choice(["Basic", "Growth", "Enterprise"], size=data_size),
        "satisfaction_score": np.random.uniform(1, 5, size=data_size)  # Target label
    }
    return pd.DataFrame(data)

# ==========================================
# STEP 2: MODEL TRAINING & MLFLOW TRACKING
# ==========================================
@step(experiment_tracker="mlflow_tracker")
def train_and_track_model(df: pd.DataFrame) -> RandomForestRegressor:
    """Trains a regression model and logs metrics/hyperparameters to MLflow."""
    X = df.drop(columns=["satisfaction_score"])
    y = df["satisfaction_score"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocessing pipelines for clean deployment artifacts
    numerical_cols = ["support_tickets", "days_active", "monthly_spend"]
    categorical_cols = ["plan_type"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            ("cat", OneHotEncoder(), categorical_cols)
        ]
    )
    
    # Bundle preprocessing and model together into a clean, deployable pipeline
    model_params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
    model = RandomForestRegressor(**model_params)
    
    # Fit
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    model.fit(X_train_proc, y_train)
    
    # Continuous Evaluation Predictions
    predictions = model.predict(X_test_proc)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    # MLOps Monitoring: Log directly to MLflow server via ZenML context
    mlflow.log_params(model_params)
    mlflow.log_metric("mse", mse)
    mlflow.log_metric("r2_score", r2)
    
    # Log model artifact to MLflow Model Registry for continuous deployment
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="customer_satisfaction_model",
        registered_model_name="Customer_CSAT_Predictor"
    )
    
    print(f"Model trained successfully. Registered in MLflow. R2: {r2:.4f}")
    return model

# ==========================================
# STEP 3: PIPELINE DEFINITION
# ==========================================
@pipeline
def continuous_csat_deployment_pipeline():
    """ZenML pipeline executing the production lifecycle."""
    raw_data = ingest_and_clean_data()
    train_and_track_model(raw_data)

if __name__ == "__main__":
    continuous_csat_deployment_pipeline()
