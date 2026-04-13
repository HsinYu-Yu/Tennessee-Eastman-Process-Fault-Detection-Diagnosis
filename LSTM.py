import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import keras_tuner as kt

warnings.filterwarnings('ignore')

# --- 1. Load Data ---
print("Loading data...")
df_free = pd.read_csv('data/fault_free_training.csv')
df_faulty = pd.read_csv('data/faulty_training.csv')

df = pd.concat([df_free, df_faulty], ignore_index=True)

variables = [col for col in df.columns if col.startswith('xmeas_') or col.startswith('xmv_')]

# --- 2. Remove Highly Correlated Variables ---
print("Calculating correlation matrix and dropping highly correlated features...")
df_sim1 = df[df['simulationRun'] == 1]
corr_matrix = df_sim1[variables].corr()
corr_abs = corr_matrix.abs()
upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]

df.drop(columns=to_drop, inplace=True)
variables = [v for v in variables if v not in to_drop]

# --- 3. Filtering Rows ---
print("Filtering rows...")
mask_run_sample = df['simulationRun'].between(1, 5) & (df['sample'] > 20)
df_filtered = df[mask_run_sample]

mask_exclude_faults = ~df_filtered['faultNumber'].isin([3, 9, 15])
df = df_filtered[mask_exclude_faults].reset_index(drop=True)

# --- 4. Scaling and Label Encoding ---
print("Scaling and Label Encoding...")
scaler = StandardScaler()
df[variables] = scaler.fit_transform(df[variables])

encoder = LabelEncoder()
df['faultNumber'] = encoder.fit_transform(df['faultNumber'])

num_classes = len(np.unique(df['faultNumber']))
input_dim = len(variables)

# --- 5. Creating Sequences & Chronological Split (No Shuffle) ---
sequence_length = 5
print(f"Creating sliding windows of length {sequence_length} to maintain temporal correlation...")

X_train_list, X_test_list = [], []
y_train_list, y_test_list = [], []

# Group by run and split chronologically (80/20 train/test).
for (fault, run), group in df.groupby(['faultNumber', 'simulationRun']):
    data_x = group[variables].values
    data_y = group['faultNumber'].values
    
    if len(data_x) >= sequence_length:
        X_seq, y_seq = [], []
        # Create sliding window
        # Predict target at the next time step.
        for i in range(len(data_x) - sequence_length):
            X_seq.append(data_x[i:i+sequence_length])
            y_seq.append(data_y[i+sequence_length])
            
        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)
        
        # Chronological split index (last 20% is test)
        split_idx = int(len(X_seq) * 0.8)
        
        X_train_list.append(X_seq[:split_idx])
        y_train_list.append(y_seq[:split_idx])
        X_test_list.append(X_seq[split_idx:])
        y_test_list.append(y_seq[split_idx:])

X_train = np.concatenate(X_train_list, axis=0)
y_train = np.concatenate(y_train_list, axis=0)
X_test = np.concatenate(X_test_list, axis=0)
y_test = np.concatenate(y_test_list, axis=0)

# Shuffle to prevent validation split from dropping tail classes.
shuffle_idx = np.random.permutation(len(X_train))
X_train = X_train[shuffle_idx]
y_train = y_train[shuffle_idx]

print(f"Train shapes: X={X_train.shape}, y={y_train.shape}")
print(f"Test shapes: X={X_test.shape}, y={y_test.shape}")

# --- 6. LSTM Hyperparameter Tuning ---
import os
model_filename = 'lstm_model.keras'

if os.path.exists(model_filename):
    print(f"\nFound existing model '{model_filename}'. Loading model...")
    lstm_model = keras.models.load_model(model_filename)
else:
    print("\nStarting Keras Tuner Random Search for LSTM...")
    tf.keras.backend.clear_session()
    
    def build_lstm_model(hp):
        model = keras.Sequential()
        # LSTM input shape: (sequence_length, features)
        model.add(keras.Input(shape=(sequence_length, input_dim)))
        
        hp_units_lstm = hp.Int('units_lstm', min_value=32, max_value=256, step=32)
        model.add(layers.LSTM(units=hp_units_lstm, activation='tanh'))
        
        model.add(layers.Dense(num_classes, activation='softmax'))
        
        hp_lr_lstm = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=hp_lr_lstm),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        return model
    
    tuner_lstm = kt.RandomSearch(
        build_lstm_model,
        objective='val_accuracy',
        max_trials=5,
        executions_per_trial=1,
        directory='keras_tuner_dir',
        project_name='lstm_standalone_tuning',
        overwrite=True
    )
    
    # Use last 20% of shuffled training data for validation.
    tuner_lstm.search(X_train, y_train, epochs=10, validation_split=0.2, verbose=0)
    best_hps_lstm = tuner_lstm.get_best_hyperparameters(num_trials=1)[0]
    print(f"LSTM Optimal units: {best_hps_lstm.get('units_lstm')}")
    print(f"LSTM Optimal learning rate: {best_hps_lstm.get('learning_rate')}")
    
    # --- 7. Train Best LSTM Model & Evaluate ---
    print("\nTraining final LSTM model with optimal hyperparameters...")
    lstm_model = tuner_lstm.hypermodel.build(best_hps_lstm)
    # Train final model on shuffled data with validation split.
    lstm_model.fit(X_train, y_train, epochs=30, validation_split=0.2, verbose=0)
    
    # Save the model
    lstm_model.save(model_filename)
    print(f"Model saved to '{model_filename}'.")

y_pred = np.argmax(lstm_model.predict(X_test, verbose=0), axis=1)
acc = accuracy_score(y_test, y_pred)
print(f"\nFinal LSTM Accuracy: {acc:.4f}")

# --- 8. Plot Confusion Matrix ---
print("Generating final LSTM confusion matrix plot...")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title(f"LSTM standalone model\nAccuracy: {acc:.4f}", fontsize=16)
plt.xlabel("Predicted Label", fontsize=12)
plt.ylabel("True Label", fontsize=12)
plt.tight_layout()
plt.savefig('lstm_standalone_confusion_matrix.png', dpi=120)
plt.close()
print("\nConfusion matrix has been saved to 'lstm_standalone_confusion_matrix.png'.")

# --- 9. Detection Delay and Shift Prediction on Testing Data ---
print("\n--- 9. Evaluating Detection Delay on Testing Data ---")
df_test = pd.read_csv('data/faulty_testing.csv')

# Use a specific run for illustration: Fault 1, Run 1
target_fault = 1
target_run = 1

print(f"Selecting Fault {target_fault}, Run {target_run} from testing data...")
mask_test = (df_test['faultNumber'] == target_fault) & (df_test['simulationRun'] == target_run)
df_run = df_test[mask_test].copy().sort_values('sample').reset_index(drop=True)

try:
    encoded_target_fault = encoder.transform([target_fault])[0]
    encoded_normal = encoder.transform([0])[0]
except Exception as e:
    print(f"Error encoding labels: {e}")
    encoded_target_fault = target_fault
    encoded_normal = 0

# Scale variables using the already fitted scaler
df_run[variables] = scaler.transform(df_run[variables])

# Sequence generation for this test run
data_x_run = df_run[variables].values
X_seq_run = []
for i in range(len(data_x_run) - sequence_length):
    X_seq_run.append(data_x_run[i:i+sequence_length])
X_seq_run = np.array(X_seq_run)

print("Predicting sequence...")
y_pred_run = np.argmax(lstm_model.predict(X_seq_run, verbose=0), axis=1)

# Shift prediction (Pad predictions to align with original time axis)
padded_y_pred = np.pad(y_pred_run, (sequence_length, 0), constant_values=encoded_normal)

# ==========================================
# Step 1: Prediction 平滑處理
# ==========================================
N_smooth = 3 # 連續 N 次預測為異常才判定為異常
padded_y_pred_smooth = np.full_like(padded_y_pred, encoded_normal)
consecutive_abnormal = 0

for i in range(len(padded_y_pred)):
    if padded_y_pred[i] != encoded_normal:
        consecutive_abnormal += 1
        # 連續次數達到 N，維持異常的類別
        if consecutive_abnormal >= N_smooth:
            padded_y_pred_smooth[i] = padded_y_pred[i]
    else:
        consecutive_abnormal = 0

# ==========================================
# Step 2: 重新評估模型表現
# ==========================================
samples = df_run['sample'].values
fault_start_sample = 160
y_true_run = np.where(samples <= fault_start_sample, encoded_normal, encoded_target_fault)

normal_mask = samples <= fault_start_sample
fault_occurred_mask = samples > fault_start_sample
total_normal = np.sum(normal_mask)

# 1. False Alarm Rate (FAR) - 在正常狀態下誤判為異常的比例
far_raw = np.sum(padded_y_pred[normal_mask] != encoded_normal) / total_normal if total_normal > 0 else 0
far_smooth = np.sum(padded_y_pred_smooth[normal_mask] != encoded_normal) / total_normal if total_normal > 0 else 0

# 2. Detection Delay - 異常發生後多久被偵測到
def get_metrics(y_pred_array):
    predicted_correctly = y_pred_array == encoded_target_fault
    detection_indices = np.where(fault_occurred_mask & predicted_correctly)[0]
    if len(detection_indices) > 0:
        first_detect_idx = detection_indices[0]
        delay = samples[first_detect_idx] - fault_start_sample
        return delay, samples[first_detect_idx]
    return None, None

delay_raw, detect_sample_raw = get_metrics(padded_y_pred)
delay_smooth, detect_sample_smooth = get_metrics(padded_y_pred_smooth)

# ==========================================
# Step 3: 結果比較與分析
# ==========================================
print(f"\n--- 效能結果比較 (Performance Comparison) ---")
print(f"[平滑前 Raw Prediction]")
print(f" - Detection Delay: {delay_raw} samples")
print(f" - False Alarm Rate (FAR): {far_raw:.2%}")

print(f"\n[平滑後 Smoothing (N={N_smooth})]")
print(f" - Detection Delay: {delay_smooth} samples")
print(f" - False Alarm Rate (FAR): {far_smooth:.2%}")

# 畫圖比較
y_true_plot = encoder.inverse_transform(y_true_run)

def to_original_labels(y_arr):
    y_valid = [x if x in encoder.classes_ else encoded_normal for x in y_arr]
    return encoder.inverse_transform(y_valid)

y_pred_raw_plot = to_original_labels(padded_y_pred)
y_pred_smooth_plot = to_original_labels(padded_y_pred_smooth)

print("\nPlotting comparison: y_true vs y_pred (Pre/Post Smoothing)...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# Subplot 1: 平滑前 (Raw)
ax1.plot(samples, y_true_plot, label='y_true (Target Fault)', linestyle='--', color='blue', linewidth=2)
ax1.plot(samples, y_pred_raw_plot, label='y_pred (Raw)', color='red', alpha=0.7, linewidth=1.5)
ax1.axvline(x=fault_start_sample, color='green', linestyle=':', label=f'Fault Introduced ({fault_start_sample})')
if delay_raw is not None:
    ax1.axvline(x=detect_sample_raw, color='purple', linestyle=':', label=f'Detected ({detect_sample_raw})')
ax1.set_title(f"Raw Prediction (Delay: {delay_raw}, FAR: {far_raw:.2%})", fontsize=14)
ax1.set_ylabel('Fault Class', fontsize=12)
ax1.legend()
ax1.grid(True)

# Subplot 2: 平滑後 (Smooth)
ax2.plot(samples, y_true_plot, label='y_true (Target Fault)', linestyle='--', color='blue', linewidth=2)
ax2.plot(samples, y_pred_smooth_plot, label=f'y_pred_smooth (N={N_smooth})', color='orange', alpha=0.9, linewidth=1.5)
ax2.axvline(x=fault_start_sample, color='green', linestyle=':', label=f'Fault Introduced ({fault_start_sample})')
if delay_smooth is not None:
    ax2.axvline(x=detect_sample_smooth, color='purple', linestyle=':', label=f'Detected ({detect_sample_smooth})')
ax2.set_title(f"Smoothed Prediction (Delay: {delay_smooth}, FAR: {far_smooth:.2%})", fontsize=14)
ax2.set_xlabel('Sample index', fontsize=12)
ax2.set_ylabel('Fault Class', fontsize=12)
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('y_true_vs_y_pred_comparison.png', dpi=120)
plt.close()
print("Saved comparison plot to 'y_true_vs_y_pred_comparison.png'.\n")

# --- 10. t-SNE Visualization of LSTM Embeddings ---
print("\n--- 10. t-SNE Visualization of LSTM Embeddings ---")
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Step 10-1: 建立中間 Keras Model，取得 LSTM 層的輸出作為 embedding
#   找到第一個 LSTM layer（含訓練好的權重），以新 Input tensor 重建 embedding model
#   這樣不論是新訓練或從磁碟 load 的模型，都能避免 "model has never been called" 錯誤
lstm_layer = next(l for l in lstm_model.layers if isinstance(l, tf.keras.layers.LSTM))
_inp = keras.Input(shape=(sequence_length, input_dim), name='tsne_input')
_out = lstm_layer(_inp)          # 複用相同 layer 及其訓練好的權重
embedding_model = keras.Model(inputs=_inp, outputs=_out)
print(f"Embedding model output shape: {embedding_model.output_shape}")

# Step 10-2: 分別對訓練集與測試集取得 LSTM embeddings
print("Extracting LSTM embeddings for train set...")
train_embeddings = embedding_model.predict(X_train, verbose=0)  # (N_train, lstm_units)
print("Extracting LSTM embeddings for test set...")
test_embeddings  = embedding_model.predict(X_test,  verbose=0)  # (N_test,  lstm_units)

# Step 10-3: 降維 — PCA 至 20 維，再 t-SNE 至 2 維
def reduce_to_2d(embeddings, n_pca=20, random_state=42):
    """PCA → t-SNE pipeline"""
    n_components_pca = min(n_pca, embeddings.shape[1])
    pca = PCA(n_components=n_components_pca, random_state=random_state)
    reduced_pca = pca.fit_transform(embeddings)
    tsne = TSNE(n_components=2, random_state=random_state, perplexity=30,
                max_iter=1000, init='pca')
    reduced_2d = tsne.fit_transform(reduced_pca)
    return reduced_2d

print("Running PCA (→20 dims) + t-SNE (→2 dims) on train embeddings...")
train_2d = reduce_to_2d(train_embeddings)
print("Running PCA (→20 dims) + t-SNE (→2 dims) on test embeddings...")
test_2d  = reduce_to_2d(test_embeddings)

# Step 10-4: 視覺化作圖
original_train_labels = encoder.inverse_transform(y_train)
original_test_labels  = encoder.inverse_transform(y_test)
unique_labels = np.unique(np.concatenate([original_train_labels, original_test_labels]))

# 建立標籤→顏色映射（使用 tab20 palette）
cmap = plt.cm.get_cmap('tab20', len(unique_labels))
label_to_color = {lbl: cmap(i) for i, lbl in enumerate(unique_labels)}

def scatter_tsne(ax, coords, labels, title):
    for lbl in unique_labels:
        mask = labels == lbl
        if mask.sum() == 0:
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=[label_to_color[lbl]],
            label=f"Fault {lbl}",
            s=8, alpha=0.6, linewidths=0
        )
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel("t-SNE Dim 1", fontsize=10)
    ax.set_ylabel("t-SNE Dim 2", fontsize=10)
    ax.grid(True, linewidth=0.4, alpha=0.5)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
scatter_tsne(axes[0], train_2d, original_train_labels,
             "LSTM Embedding t-SNE — Train Set")
scatter_tsne(axes[1], test_2d,  original_test_labels,
             "LSTM Embedding t-SNE — Test Set")

# 統一圖例放在右側外
handles = [
    plt.Line2D([0], [0], marker='o', color='w',
               markerfacecolor=label_to_color[lbl],
               markersize=7, label=f"Fault {lbl}")
    for lbl in unique_labels
]
fig.legend(handles=handles, title="Fault Class",
           loc='center right', bbox_to_anchor=(1.0, 0.5),
           fontsize=9, title_fontsize=10, framealpha=0.8)
fig.suptitle("LSTM Layer Output — t-SNE Visualization\n(PCA→20 dims, t-SNE→2 dims, random_state=42)",
             fontsize=14, fontweight='bold', y=1.01)

plt.tight_layout(rect=[0, 0, 0.88, 1])
plt.savefig('lstm_tsne_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("t-SNE visualization saved to 'lstm_tsne_visualization.png'.")

