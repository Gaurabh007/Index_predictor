import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential              # type: ignore
from tensorflow.keras.models import load_model                       #type:ignore
from tensorflow.keras.callbacks import EarlyStopping        # type: ignore
from tensorflow.keras.layers import LSTM, Dense, Dropout    # type: ignore
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error




print("Initiating the Future Prediction ...")

# Load the previously saved model
model = load_model("nifty_lstm_model.h5")
print("✅ Model loaded successfully")

