import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model                      #type:ignore
from tensorflow.keras.models import Sequential                      # type: ignore
from tensorflow.keras.callbacks import EarlyStopping                # type: ignore
from tensorflow.keras.layers import LSTM, Dense, Dropout            # type: ignore
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Check for GPU availability
print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ GPU available. Using:", gpus[0])
else:
    print("❌ No GPU found. Running on CPU.")
# ----------------------------------------------------------------------------------------------------------------------

Path = "Dataset\Final_Ones\Final_scaled_data.csv"
scaler = joblib.load('indian_scaler.save')

df = pd.read_csv(Path)

# Prepare features
features = df[['open', 'high', 'low', 'close', 'Price', 'Open', 'High', 'Low']].values

# Create sequences
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i, 3])                        # Index 3 → Nifty 'close'
    return np.array(X), np.array(y)

sequence_length = 60
X, y = create_sequences(features, sequence_length)

# Train-test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# Build and train model on GPU if available
with tf.device('/GPU:0' if gpus else '/CPU:0'):
    model = Sequential()
    model.add(LSTM(128, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
    model.add(Dropout(0.1))
    model.add(LSTM(64))
    model.add(Dropout(0.1))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=64,
        validation_data=(X_test, y_test),
        callbacks=[early_stop]
    )                                                           ##R2 score: 0.90 (BEST)


# Save the trained LSTM model after training
model.save("nifty_lstm_model.h5") 
print("Model saved as nifty_lstm_model.h5")


# Predict on test set (also on GPU if available)
with tf.device('/GPU:0' if gpus else '/CPU:0'):
    predicted = model.predict(X_test)


print("Printing the Actual and Predicted Data ...")
predicted_actual = scaler.inverse_transform(predicted)
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

# Create DataFrame with scaled values (or actual if inverse transformed)
df_results = pd.DataFrame({
    'Actual_Close': y_test.flatten(),
    'Predicted_Close': predicted.flatten()
})

print(df_results.head(10)) 



# Calculate Metrics
r2 = r2_score(y_test, predicted)
rmse = np.sqrt(mean_squared_error(y_test, predicted))
mae = mean_absolute_error(y_test, predicted)

print(f"R2 Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

# Plot results
plt.figure(figsize=(12, 6))
plt.plot(y_test, label='Actual Nifty Close', color='blue')
plt.plot(predicted, label='Predicted Nifty Close', color='red')
plt.title('Nifty 50 Minute-wise Close Price Prediction')
plt.xlabel('Time Steps')
plt.ylabel('Scaled Close Price')
plt.legend()
plt.grid(True)
plt.show()


# ============================================|Future Prediction|=======================================================

print("Initiating the Future Prediction ...")


# Load the previously saved model
model = load_model("nifty_lstm_model.h5")
print("✅ Model loaded successfully")


features_only_indian = df[['open', 'high', 'low', 'close']].values

# Load last 60 minutes for prediction
sequence = features_only_indian[-60:].tolist()

predictions_scaled = []

# Generate time slots for 3rd Feb 2025
import datetime
start_time = datetime.datetime.strptime("09:15", "%H:%M")
time_slots = [(start_time + datetime.timedelta(minutes=i)).strftime("%H:%M") for i in range(375)]

# Loop to predict 375 minutes ahead
print("Predicting the next minutes one by one ... ")
for _ in range(375):
    input_seq = np.array(sequence[-60:]).reshape(1, 60, 4)
    pred_scaled = model.predict(input_seq, verbose=0)[0][0]
    predictions_scaled.append(pred_scaled)

    last_row = sequence[-1].copy()
    last_row[3] = pred_scaled
    sequence.append(last_row)

print("Minute-by-minute prediction completed ... ")


# Inverse transform
print("Transforming the data for better understanding ...")
predictions_scaled = np.array(predictions_scaled).reshape(-1, 1)
predictions_actual = scaler.inverse_transform(predictions_scaled)

# Prepare final DataFrame
df_predicted = pd.DataFrame({
    'Date': ['2025-02-03'] * 375,
    'Time': time_slots,
    'Predicted_Close': predictions_actual.flatten()
})

print(df_predicted.head())

