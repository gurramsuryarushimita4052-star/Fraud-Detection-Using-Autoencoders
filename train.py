import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Load dataset
df = pd.read_csv("dataset/creditcard.csv")

print("Dataset Loaded Successfully!")

# Separate normal and fraud transactions
normal_data = df[df["Class"] == 0]
fraud_data = df[df["Class"] == 1]

# Remove Time and Class columns
X_normal = normal_data.drop(["Time", "Class"], axis=1)
X_fraud = fraud_data.drop(["Time", "Class"], axis=1)

# Split normal data
X_train, X_temp = train_test_split(
    X_normal,
    test_size=0.3,
    random_state=42
)

X_validation, X_test_normal = train_test_split(
    X_temp,
    test_size=0.5,
    random_state=42
)

# Prepare test data
X_test = pd.concat([X_test_normal, X_fraud])
y_test = np.concatenate([
    np.zeros(len(X_test_normal)),
    np.ones(len(X_fraud))
])

# Scale data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_validation_scaled = scaler.transform(X_validation)
X_test_scaled = scaler.transform(X_test)

# Build Autoencoder
input_dim = X_train_scaled.shape[1]

input_layer = Input(shape=(input_dim,))

encoded = Dense(16, activation="relu")(input_layer)
encoded = Dense(8, activation="relu")(encoded)

decoded = Dense(16, activation="relu")(encoded)
decoded = Dense(input_dim, activation="linear")(decoded)

autoencoder = Model(input_layer, decoded)

# Compile model
autoencoder.compile(
    optimizer="adam",
    loss="mse"
)

print("\nAutoencoder Model Created!")

# Train model
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = autoencoder.fit(
    X_train_scaled,
    X_train_scaled,
    epochs=30,
    batch_size=256,
    validation_data=(
        X_validation_scaled,
        X_validation_scaled
    ),
    callbacks=[early_stop],
    shuffle=True
)

# Calculate validation reconstruction errors
validation_predictions = autoencoder.predict(
    X_validation_scaled
)

validation_errors = np.mean(
    np.square(X_validation_scaled - validation_predictions),
    axis=1
)

# Select anomaly threshold
threshold = np.percentile(validation_errors, 95)

# Save model and preprocessing objects
autoencoder.save("artifacts/autoencoder.keras")

joblib.dump(scaler, "artifacts/scaler.pkl")
joblib.dump(threshold, "artifacts/threshold.pkl")

print("\nModel Training Completed!")
print("Anomaly Threshold:", threshold)

# Test model
test_predictions = autoencoder.predict(X_test_scaled)

test_errors = np.mean(
    np.square(X_test_scaled - test_predictions),
    axis=1
)

y_pred = (test_errors > threshold).astype(int)

from sklearn.metrics import classification_report, confusion_matrix

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nModel and preprocessing files saved successfully!")