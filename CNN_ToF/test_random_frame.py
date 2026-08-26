import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================
CSV_FILENAME = "tof_dataset.csv"
TFLITE_MODEL_PATH = "Model/tof_cnn_model.tflite"
ENCODER_SAVE_PATH = "Model/label_encoder.pkl"

# Verify files exist
for path in [CSV_FILENAME, TFLITE_MODEL_PATH, ENCODER_SAVE_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}")

# ============================================================================
# 1. LOAD ARTIFACTS
# ============================================================================

with open(ENCODER_SAVE_PATH, 'rb') as f:
    label_encoder = pickle.load(f)

df = pd.read_csv(CSV_FILENAME)

# Load TFLite Model
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# ============================================================================
# 2. PICK RANDOM SAMPLE & PREPROCESS
# ============================================================================
random_idx = np.random.randint(0, len(df))
sample_row = df.iloc[random_idx]

actual_label = sample_row['label']
raw_pixels = sample_row.drop(['timestamp', 'label']).values.astype(np.float32)

# Preprocess for model: Scale -> Reshape to (1, 8, 8, 1)
input_tensor = raw_pixels.reshape(1, 8, 8, 1).astype(np.float32)

# ============================================================================
# 3. RUN INFERENCE
# ============================================================================
interpreter.set_tensor(input_details[0]['index'], input_tensor)
interpreter.invoke()
probabilities = interpreter.get_tensor(output_details[0]['index'])[0]

predicted_idx = np.argmax(probabilities)
predicted_label = label_encoder.classes_[predicted_idx]

# ============================================================================
# 4. PLOT FRAME & PROBABILITIES
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: 8x8 Matrix Visual
matrix_2d = raw_pixels.reshape((8, 8))
im = ax1.imshow(matrix_2d, cmap='viridis')
ax1.set_title(f"Raw 8x8 ToF Frame\nActual Label: '{actual_label}'")
fig.colorbar(im, ax=ax1, label='Distance (mm)')

# Annotate pixel values inside the grid
for i in range(8):
    for j in range(8):
        val = int(matrix_2d[i, j])
        ax1.text(j, i, str(val), ha='center', va='center',
                 color='black' if val > 300 else 'white', fontsize=8)

# Plot 2: Class Probabilities Bar Chart
classes = label_encoder.classes_
bars = ax2.barh(classes, probabilities * 100, color='skyblue')

# Highlight the predicted class
bars[predicted_idx].set_color('limegreen')

ax2.set_xlim(0, 100)
ax2.set_xlabel('Probability (%)')
ax2.set_title(f"Model Prediction: '{predicted_label}'\nConfidence: {probabilities[predicted_idx]*100:.1f}%")
ax2.grid(axis='x', linestyle='--', alpha=0.7)

# Annotate percentage numbers on bars
for bar, prob in zip(bars, probabilities):
    width = bar.get_width()
    ax2.text(width + 1, bar.get_y() + bar.get_height()/2, f'{prob*100:.1f}%',
             va='center', ha='left', fontsize=9)

plt.tight_layout()
plt.show()