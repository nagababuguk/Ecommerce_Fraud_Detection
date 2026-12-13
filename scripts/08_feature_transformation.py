import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
models = root / "models"

models.mkdir(exist_ok=True)

TARGET = "Is Fraudulent"

# Load dataset splits
datasets = {
    "Training": pd.read_csv(
        outputs / "Training_Dataset.csv"
    ),
    "Validation": pd.read_csv(
        outputs / "Validation_Dataset.csv"
    ),
    "Testing": pd.read_csv(
        outputs / "Testing_Dataset.csv"
    ),
    "External_Test": pd.read_csv(
        outputs / "External_Test_Dataset.csv"
    )
}

# Separate training features and target
X_train = datasets["Training"].drop(columns=[TARGET])

# Identify categorical and numerical features
categorical_features = [
    "Payment Method",
    "Product Category",
    "Device Used"
]

numerical_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

print("Numerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)

# Numerical preprocessing pipeline
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing pipeline
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# Combine preprocessing operations
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Fit exclusively on training data
preprocessor.fit(X_train)

# Obtain transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Save fitted preprocessing pipeline
joblib.dump(
    preprocessor,
    models / "Preprocessing_Pipeline.joblib"
)

# Transform each dataset
summary = []

for name, data in datasets.items():

    X = data.drop(columns=[TARGET])
    y = data[TARGET].to_numpy(dtype=np.int64)

    X_transformed = preprocessor.transform(X)
    X_transformed = X_transformed.astype(np.float32)

    print("\n" + "=" * 60)
    print("Dataset:", name)
    print("Original feature shape:", X.shape)
    print("Transformed feature shape:", X_transformed.shape)
    print("Missing values:", np.isnan(X_transformed).sum())
    print("Infinite values:", np.isinf(X_transformed).sum())

    # Save features and labels
    np.save(
        outputs / f"X_{name}.npy",
        X_transformed
    )

    np.save(
        outputs / f"y_{name}.npy",
        y
    )

    summary.append({
        "Dataset": name,
        "Records": len(y),
        "Original Features": X.shape[1],
        "Transformed Features": X_transformed.shape[1],
        "Missing Values": np.isnan(X_transformed).sum(),
        "Infinite Values": np.isinf(X_transformed).sum()
    })

# Save feature names
pd.DataFrame({
    "Feature": feature_names
}).to_csv(
    outputs / "Transformed_Feature_Names.csv",
    index=False
)

# Save transformation summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    outputs / "Feature_Transformation_Summary.csv",
    index=False
)

print("\nFEATURE TRANSFORMATION SUMMARY")
print(summary_df.to_string(index=False))

print("\nFeature transformation completed successfully.")