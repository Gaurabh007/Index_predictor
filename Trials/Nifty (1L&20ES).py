import tensorflow as tf

# Check for GPU availability
print("Num GPUs Available:", len(tf.config.list_physical_devices('GPU')))

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print("✅ GPU available. Using:", gpus[0])
else:
    print("❌ No GPU found. Running on CPU.")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import LSTM, Dense, Dropout # type: ignore
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Path = "/content/drive/MyDrive/Index Predictor/Dataset/Final_Ones/Final_scaled_data.csv"
Path = "Final_scaled_data.csv"

df = pd.read_csv(Path)

# STEP 4: Prepare features
features = df[['open', 'high', 'low', 'close', 'Price', 'Open', 'High', 'Low']].values

# STEP 5: Create sequences
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i, 3])  # Index 3 → Nifty 'close'
    return np.array(X), np.array(y)

sequence_length = 60
X, y = create_sequences(features, sequence_length)

# STEP 6: Train-test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# STEP 7 & 8: Build and train model on GPU if available
with tf.device('/GPU:0' if gpus else '/CPU:0'):
    model = Sequential()
    model.add(LSTM(128, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
    model.add(Dropout(0.2))
    model.add(LSTM(64, return_sequences=True))                                            # 🔍 Newly added LSTM layer
    model.add(Dropout(0.2))
    model.add(LSTM(32))                         
    model.add(Dropout(0.1))
    model.add(Dense(1))

    model.compile(optimizer='adam', loss='mse')

    early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)      #update: patience=20

    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=64,
        validation_data=(X_test, y_test),
        callbacks=[early_stop]
    )                                                 

# STEP 10: Predict on test set (also on GPU if available)
with tf.device('/GPU:0' if gpus else '/CPU:0'):
    predicted = model.predict(X_test)


# STEP 11: Calculate Metrics
r2 = r2_score(y_test, predicted)
rmse = np.sqrt(mean_squared_error(y_test, predicted))
mae = mean_absolute_error(y_test, predicted)

print(f"R² Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

# STEP 12: Plot results
plt.figure(figsize=(12, 6))
plt.plot(y_test, label='Actual Nifty Close', color='blue')
plt.plot(predicted, label='Predicted Nifty Close', color='red')
plt.title('Nifty 50 Minute-wise Close Price Prediction')
plt.xlabel('Time Steps')
plt.ylabel('Scaled Close Price')
plt.legend()
plt.grid(True)
plt.show()

# STEP 13: Plot Actual vs Predicted (Zoomed on recent 1000 points for clarity)
plt.figure(figsize=(12, 6))
plt.plot(y_test[-1000:], label='Actual Nifty Close', color='blue')
plt.plot(predicted[-1000:], label='Predicted Nifty Close', color='red')
plt.title('Nifty 50 Close Price Prediction (Last 1000 Points)')
plt.xlabel('Time Steps')
plt.ylabel('Scaled Close Price')  # If still in scaled format
plt.legend()
plt.grid(True)
plt.show()

