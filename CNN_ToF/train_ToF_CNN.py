import os
import time
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    average_precision_score
)

# ============================================================================
# CONFIGURATION & PATH SETUP
# ============================================================================
MODEL_DIR = "Model"
os.makedirs(MODEL_DIR, exist_ok=True)  # Ensures 'Model/' folder exists

CSV_PATH = "tof_dataset.csv"
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

KERAS_MODEL_PATH = os.path.join(MODEL_DIR, "tof_cnn_model.keras")
FLOAT32_TFLITE_PATH = os.path.join(MODEL_DIR, "tof_cnn_model.tflite")
INT8_TFLITE_PATH = os.path.join(MODEL_DIR, "tof_cnn_model_int8.tflite")
EVAL_PLOT_PATH = os.path.join(MODEL_DIR, "model_evaluation.png")


BATCHSIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 50


# ============================================================================
# 1. DATA PREPROCESSING FUNCTION
# ============================================================================
def load_and_preprocess_data(csv_path=CSV_PATH, encoder_path=ENCODER_PATH):
    """Loads CSV dataset, normalizes 8x8 distances, reshapes for CNN, and saves preprocessing objects."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    print(f"Loading dataset from '{csv_path}'...")
    df = pd.read_csv(csv_path)

    X = df.drop(columns=['timestamp', 'label']).values
    y_raw = df['label'].values

    # Encode string labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    # Reshape 1D 64 features into 2D grid (8x8x1) for Conv2D
    X = X.reshape(-1, 8, 8, 1)

    # Split train (80%) / test (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Save artifacts for live inference
    with open(encoder_path, 'wb') as f:
        pickle.dump(label_encoder, f)

    print(f"Data ready: {X_train.shape[0]} train samples, {X_test.shape[0]} test samples.")
    print(f"Classes ({len(label_encoder.classes_)}): {list(label_encoder.classes_)}")
    
    return X_train, X_test, y_train, y_test, label_encoder


# ============================================================================
# 2. MODEL BUILDING FUNCTION
# ============================================================================
def build_cnn_model(input_shape=(8, 8, 1), num_classes=5, learning_rate=LEARNING_RATE):
    """Constructs and compiles the custom CNN architecture."""
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(8, kernel_size=(3, 3), activation='relu'),
        tf.keras.layers.Conv2D(16, kernel_size=(3, 3), activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ============================================================================
# 3. TRAINING FUNCTION
# ============================================================================
def train_model(model, X_train, y_train, X_test, y_test, epochs=EPOCHS, batch_size=BATCHSIZE, save_path=KERAS_MODEL_PATH):
    """Trains the Keras model and saves the trained weights."""
    print("\nStarting Training...")
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        verbose=1
    )
    model.save(save_path)
    print(f"Saved trained Keras model to '{save_path}'")
    return history


# ============================================================================
# 4. PLOT CONFUSION MATRIX & PRECISION-RECALL CURVES
# ============================================================================
def plot_evaluation_plots(y_test, y_pred_probs, class_names, save_path=EVAL_PLOT_PATH):
    """Generates side-by-side plots for Confusion Matrix and Precision-Recall Curves."""
    n_classes = len(class_names)
    y_pred = np.argmax(y_pred_probs, axis=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # --- PLOT 1: CONFUSION MATRIX ---
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap='Blues', ax=ax1, values_format='d', colorbar=False)
    ax1.set_title("Confusion Matrix", fontsize=13, fontweight='bold')
    ax1.tick_params(axis='x', rotation=30)

    # --- PLOT 2: PRECISION-RECALL CURVE (One-vs-Rest) ---
    if n_classes > 2:
        y_test_bin = label_binarize(y_test, classes=range(n_classes))
        for i in range(n_classes):
            precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_pred_probs[:, i])
            ap = average_precision_score(y_test_bin[:, i], y_pred_probs[:, i])
            ax2.plot(recall, precision, lw=2, label=f'{class_names[i]} (AP = {ap:.2f})')
    else:
        precision, recall, _ = precision_recall_curve(y_test, y_pred_probs[:, 1])
        ap = average_precision_score(y_test, y_pred_probs[:, 1])
        ax2.plot(recall, precision, lw=2, label=f'AP = {ap:.2f}')

    ax2.set_xlabel('Recall', fontsize=11)
    ax2.set_ylabel('Precision', fontsize=11)
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlim([0.0, 1.0])
    ax2.set_title("Precision-Recall Curve (One-vs-Rest)", fontsize=13, fontweight='bold')
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved evaluation plots to '{save_path}'")
    plt.show()


# ============================================================================
# 5. KERAS EVALUATION & LATENCY BENCHMARK
# ============================================================================
def evaluate_keras_model(model, X_test, y_test, class_names):
    """Evaluates classification accuracy, measures latency, and generates plots."""
    print("\n--- Keras Model Evaluation ---")
    
    # Warm-up pass
    _ = model.predict(X_test[:1], verbose=0)

    start = time.perf_counter()
    y_pred_probs = model.predict(X_test, verbose=0)
    end = time.perf_counter()

    batch_time_ms = (end - start) * 1000
    avg_latency_ms = batch_time_ms / len(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print(classification_report(y_test, y_pred, target_names=class_names))
    print(f"Batch Time ({len(X_test)} frames): {batch_time_ms:.2f} ms")
    print(f"Avg Latency per Frame: {avg_latency_ms:.4f} ms ({1000/avg_latency_ms:.1f} FPS)")

    plot_evaluation_plots(y_test, y_pred_probs, class_names)


# ============================================================================
# 6. TFLITE EXPORT (FLOAT32)
# ============================================================================
def export_tflite_float32(model, output_path=FLOAT32_TFLITE_PATH):
    """Converts Keras model to standard Float32 TFLite format."""
    print(f"\nExporting Float32 TFLite model to '{output_path}'...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_kb = os.path.getsize(output_path) / 1024
    print(f"Float32 TFLite exported successfully ({size_kb:.2f} KB).")
    return output_path


# ============================================================================
# 7. TFLITE QUANTIZATION (FULL INT8)
# ============================================================================
def quantize_tflite_int8(model, X_calibration, output_path=INT8_TFLITE_PATH):
    """Quantizes the model to full INT8 precision using representative calibration."""
    print(f"\nQuantizing model to Full INT8 TFLite -> '{output_path}'...")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def representative_data_gen():
        for i in range(min(100, len(X_calibration))):
            sample = np.expand_dims(X_calibration[i], axis=0).astype(np.float32)
            yield [sample]

    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32

    tflite_int8_model = converter.convert()

    with open(output_path, 'wb') as f:
        f.write(tflite_int8_model)

    size_kb = os.path.getsize(output_path) / 1024
    print(f"INT8 Quantized TFLite model saved to '{output_path}' ({size_kb:.2f} KB).")
    return output_path


# ============================================================================
# 8. TFLITE INFERENCE BENCHMARK FUNCTION
# ============================================================================
def benchmark_tflite(tflite_path, X_test, y_test=None):
    """Benchmarks frame-by-frame latency and accuracy for a given TFLite file."""
    print(f"\n--- Benchmarking TFLite Model: '{tflite_path}' ---")
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Warm-up pass
    sample = np.array(X_test[0:1], dtype=np.float32)
    interpreter.set_tensor(input_details[0]['index'], sample)
    interpreter.invoke()

    latencies_ms = []
    predictions = []
    
    for frame_data in X_test:
        frame = np.array([frame_data], dtype=np.float32)
        
        t0 = time.perf_counter()
        interpreter.set_tensor(input_details[0]['index'], frame)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]['index'])
        t1 = time.perf_counter()
        
        latencies_ms.append((t1 - t0) * 1000)
        predictions.append(np.argmax(output[0]))

    avg_ms = np.mean(latencies_ms)
    size_kb = os.path.getsize(tflite_path) / 1024
    
    print(f"  * Model Size:  {size_kb:.2f} KB")
    print(f"  * Avg Latency: {avg_ms:.4f} ms / frame")
    print(f"  * Throughput:  {1000 / avg_ms:.1f} FPS")
    
    if y_test is not None:
        acc = np.mean(np.array(predictions) == y_test) * 100
        print(f"  * Accuracy:    {acc:.2f}%")


# ============================================================================
# CLI ENTRY POINT
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ToF 8x8 Sensor CNN Pipeline")
    parser.add_argument("--train", action="store_true", help="Run full data preprocessing and training pipeline")
    parser.add_argument("--quantize", action="store_true", help="Quantize existing model to INT8 TFLite")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark TFLite models")
    args = parser.parse_args()

    if not any(vars(args).values()):
        args.train = True
        args.quantize = True
        args.benchmark = True

    if args.train:
        X_train, X_test, y_train, y_test, label_encoder = load_and_preprocess_data()
        model = build_cnn_model(num_classes=len(label_encoder.classes_))
        train_model(model, X_train, y_train, X_test, y_test, epochs=50, save_path=KERAS_MODEL_PATH)
        evaluate_keras_model(model, X_test, y_test, label_encoder.classes_)
        export_tflite_float32(model, FLOAT32_TFLITE_PATH)

    if args.quantize:
        if 'model' not in locals():
            model = tf.keras.models.load_model(KERAS_MODEL_PATH)
        if 'X_train' not in locals():
            X_train, X_test, y_train, y_test, _, _ = load_and_preprocess_data()
            
        quantize_tflite_int8(model, X_train, INT8_TFLITE_PATH)

    if args.benchmark:
        if 'X_test' not in locals():
            _, X_test, _, y_test, _, _ = load_and_preprocess_data()
            
        if os.path.exists(FLOAT32_TFLITE_PATH):
            benchmark_tflite(FLOAT32_TFLITE_PATH, X_test, y_test)
            
        if os.path.exists(INT8_TFLITE_PATH):
            benchmark_tflite(INT8_TFLITE_PATH, X_test, y_test)