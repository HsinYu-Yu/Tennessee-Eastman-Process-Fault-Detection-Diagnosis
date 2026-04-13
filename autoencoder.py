import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, LSTM, RepeatVector, TimeDistributed
from tensorflow import keras
import keras_tuner as kt
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# 將連續的數值轉換成具有時間序列長度 (sequence_length) 的窗口
def create_sequences(df, variables, sequence_length=5):
    X_seq_list = []
    # 根據 faultNumber 與 simulationRun 群組，確保不跨越獨立的實驗產生錯誤的時序
    for (fault, run), group in df.groupby(['faultNumber', 'simulationRun']):
        data_x = group[variables].values
        if len(data_x) >= sequence_length:
            X_seq = []
            for i in range(len(data_x) - sequence_length + 1):
                X_seq.append(data_x[i:i+sequence_length])
            X_seq_list.append(np.array(X_seq))
            
    if len(X_seq_list) > 0:
        return np.concatenate(X_seq_list, axis=0)
    else:
        return np.array([])

def main():
    # =============== 1. 資料讀取與前處理 ===============
    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    fault_free_file = os.path.join(data_dir, "fault_free_training.csv")
    faulty_file = os.path.join(data_dir, "faulty_training.csv")

    print("正在載入資料...")
    df_free = pd.read_csv(fault_free_file)
    df_faulty = pd.read_csv(faulty_file)

    variables = [col for col in df_free.columns if col.startswith('xmeas_') or col.startswith('xmv_')]

    # --- 移除高相關特徵 ---
    print("計算相關係數矩陣並移除高相關特徵...")
    df_sim1 = df_free[df_free['simulationRun'] == 1]
    corr_matrix = df_sim1[variables].corr()
    corr_abs = corr_matrix.abs()
    upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]

    variables = [v for v in variables if v not in to_drop]
    print(f"移除了 {len(to_drop)} 個特徵。")

    # --- 篩選行 (Row) ---
    def filter_data(df):
        # 條件 1: 比照 LSTM，限定 simulationRun == 1~5，且過濾最初的樣本 (sample > 20)
        mask_run_sample = df['simulationRun'].between(1, 5) & (df['sample'] > 20)
        df_filtered = df[mask_run_sample]
        # 條件 2: 排除難以定義的 faults
        mask_exclude_faults = ~df_filtered['faultNumber'].isin([3, 9, 15])
        return df_filtered[mask_exclude_faults].reset_index(drop=True)

    print("過濾資料中...")
    df_free_filtered = filter_data(df_free)
    df_faulty_filtered = filter_data(df_faulty)
    
    # 確保 faulty 裡面都是標籤大於 0 的真正異常資料
    df_faulty_filtered = df_faulty_filtered[df_faulty_filtered['faultNumber'] > 0].reset_index(drop=True)

    print("建立分割與標準化...")
    # 切割正常訓練集 (80%) 與測試集 (20%)
    split_idx = int(len(df_free_filtered) * 0.8)
    df_train = df_free_filtered.iloc[:split_idx].copy()
    df_test_normal = df_free_filtered.iloc[split_idx:].copy()

    # 進行資料標準化 (Standardization)，嚴格避免 Data Leakage (僅 Fit 於 df_train)
    scaler = StandardScaler()
    df_train.loc[:, variables] = scaler.fit_transform(df_train[variables])
    df_test_normal.loc[:, variables] = scaler.transform(df_test_normal[variables])
    df_faulty_filtered.loc[:, variables] = scaler.transform(df_faulty_filtered[variables])

    # 產生時間序列窗口 (Window size = 5)
    sequence_length = 5
    print(f"建立長度為 {sequence_length} 的 LSTM 時間序列窗口...")
    X_train_seq = create_sequences(df_train, variables, sequence_length)
    X_test_normal_seq = create_sequences(df_test_normal, variables, sequence_length)
    X_test_faulty_seq = create_sequences(df_faulty_filtered, variables, sequence_length)

    # 由於異常資料可能過於龐大，且為了避免在 DataFrame 隨機取樣破壞掉時間序列的連續性
    # 這裡我們選擇在生成完整的時間序列後，再隨機抽取 1000 筆異常序列出來
    if len(X_test_faulty_seq) > 1000:
        # np.random.choice 用於不重複抽取 1000 個 index
        random_indices = np.random.choice(len(X_test_faulty_seq), 1000, replace=False)
        X_test_faulty_seq = X_test_faulty_seq[random_indices]

    print(f"訓練集 (正常序列形狀): {X_train_seq.shape}")
    print(f"測試集 (正常序列形狀): {X_test_normal_seq.shape}")
    print(f"測試集 (異常序列形狀): {X_test_faulty_seq.shape}")

    # 合併測試集，0: 正常，1: 異常
    X_test_seq = np.vstack([X_test_normal_seq, X_test_faulty_seq])
    y_test_seq = np.hstack([np.zeros(len(X_test_normal_seq)), np.ones(len(X_test_faulty_seq))])

    # 隨機打亂訓練集能幫助模型學習
    shuffle_idx = np.random.permutation(len(X_train_seq))
    X_train_seq = X_train_seq[shuffle_idx]

    # =============== 2. 建立與訓練 LSTM-Autoencoder 模型 ===============
    input_dim = X_train_seq.shape[2]

    def build_lstm_autoencoder(hp):
        model = Sequential()
        model.add(Input(shape=(sequence_length, input_dim)))
        
        # 開放讓模型調校超參數
        hp_units = hp.Int('lstm_units', min_value=32, max_value=128, step=32)
        hp_bottleneck = hp.Int('bottleneck', min_value=8, max_value=32, step=8)
        
        # Encoder (壓縮層): 輸出只有最後一個時間點的 Context Tensor
        model.add(LSTM(hp_units, activation='tanh', return_sequences=False))
        # Bottleneck
        model.add(Dense(hp_bottleneck, activation='relu'))
        
        # Decoder (還原層): 先將 Tensor 複製為 Time-Series 格式
        model.add(RepeatVector(sequence_length))
        model.add(LSTM(hp_units, activation='tanh', return_sequences=True))
        
        # 一次重建回原本維度
        model.add(TimeDistributed(Dense(input_dim)))
        
        hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=hp_learning_rate), loss='mse')
        
        return model

    print("\n開始進行 LSTM-Autoencoder 超參數優化 (Keras Tuner)...")
    tuner = kt.RandomSearch(
        build_lstm_autoencoder,
        objective='val_loss',
        max_trials=3,
        executions_per_trial=1,
        directory='keras_tuner_dir',
        project_name='lstm_autoencoder_tuning',
        overwrite=True
    )

    tuner.search(X_train_seq, X_train_seq, epochs=50, validation_split=0.2, verbose=1)
    
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print(f"\n最佳 LSTM 神經元數量: {best_hps.get('lstm_units')}")
    print(f"最佳瓶頸層(Bottleneck)大小: {best_hps.get('bottleneck')}")
    print(f"最佳學習率 (LR): {best_hps.get('learning_rate')}")

    print("\n使用最佳超參數重新訓練 LSTM-Autoencoder 模型...")
    autoencoder = tuner.hypermodel.build(best_hps)
    autoencoder.summary()
    
    history = autoencoder.fit(
        X_train_seq, X_train_seq,
        epochs=30, # 超參數優化後進行正式的訓練
        batch_size=128,
        validation_split=0.1,
        verbose=1
    )

    # =============== 3. 異常檢測與評估 ===============
    print("\n計算時間序列重建誤差 (Temporal MSE) 中...")
    
    # 全部測試預測並計算整個 sequence_length * features 空間的平均 MSE
    reconstructions = autoencoder.predict(X_test_seq)
    mse = np.mean(np.power(X_test_seq - reconstructions, 2), axis=(1, 2))

    reconstructions_normal = autoencoder.predict(X_test_normal_seq)
    mse_normal = np.mean(np.power(X_test_normal_seq - reconstructions_normal, 2), axis=(1, 2))

    # 由於是 LSTM-Autoencoder，為了讓 Recall 提高、抓出更多細微異常，
    # 這裡將閾值設為正常預測的 95th 百分位數 (相對於此前的 99th 會比較準確地捕捉稍微偏移的異常)
    threshold_percentile = 95
    threshold = np.percentile(mse_normal, threshold_percentile)
    print(f"\n設定的 Threshold (正常測試資料之 {threshold_percentile}th percentile): {threshold:.4f}")

    y_pred = (mse > threshold).astype(int)

    print("\n--- 異常檢測結果報告 ---")
    print(classification_report(y_test_seq, y_pred, target_names=["Normal (0)", "Anomaly (1)"]))

    auc_score = roc_auc_score(y_test_seq, mse)
    print(f"AUC-ROC Score: {auc_score:.4f}")

    # =============== 4. 視覺化 ===============
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    plt.figure(figsize=(10, 5))
    sns.histplot(mse[y_test_seq == 0], bins=100, color='blue', alpha=0.6, label='Normal (True 0)', stat='density')
    sns.histplot(mse[y_test_seq == 1], bins=100, color='red', alpha=0.6, label='Anomaly (True 1)', stat='density')
    plt.axvline(x=threshold, color='black', linestyle='--', label=f'Threshold ({threshold:.2f})')
    plt.xlim(0, threshold * 4) 
    plt.title('LSTM-Autoencoder Reconstruction Error (MSE) Distribution')
    plt.xlabel('Mean Squared Error (MSE)')
    plt.ylabel('Density')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'lstm_autoencoder_mse_distribution.png'))
    plt.close()

    cm = confusion_matrix(y_test_seq, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal (0)', 'Anomaly (1)'], 
                yticklabels=['Normal (0)', 'Anomaly (1)'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title(f'LSTM-Autoencoder\nAUC: {auc_score:.4f}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'lstm_autoencoder_confusion_matrix.png'))
    plt.close()

    print(f"\n已經儲存視覺化結果至:\n- {os.path.join(output_dir, 'lstm_autoencoder_mse_distribution.png')}\n- {os.path.join(output_dir, 'lstm_autoencoder_confusion_matrix.png')}")

    # =============== 5. 進階分析：False Negatives (漏報) 分析 ===============
    print("\n執行 漏報 (False Negatives) 與 正常資料 的 PCA 降維視覺化比對...")
    from sklearn.decomposition import PCA
    
    # 為了作圖，取每個時間序列窗口的最後一個時間點作為靜態代表特徵 (shape: batch_size, features)
    X_last_step = X_test_seq[:, -1, :]
    
    # 執行 PCA 降維至 2 維
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_last_step)
    
    # 區分資料點類別
    idx_normal = (y_test_seq == 0)
    idx_detected_anomaly = (y_test_seq == 1) & (y_pred == 1) # True positive: 有抓到的異常
    idx_missed_anomaly = (y_test_seq == 1) & (y_pred == 0)   # False negative: 錯認為正常的真實異常
    
    plt.figure(figsize=(10, 8))
    
    # 3. 繪製有成功抓到的異常 (用紅色叉叉作對比，放入底層 zorder=1)
    if np.sum(idx_detected_anomaly) > 0:
        plt.scatter(X_pca[idx_detected_anomaly, 0], X_pca[idx_detected_anomaly, 1], alpha=0.3, s=20, color='red', marker='x', label='Detected Anomaly', zorder=1)

    # 1. 繪製真實正常的點 (用藍色稍微透明，放在中間層 zorder=2)
    plt.scatter(X_pca[idx_normal, 0], X_pca[idx_normal, 1], alpha=0.3, s=10, color='blue', label='True Normal', zorder=2)
    
    # 2. 繪製模型沒抓到的異常 (用顯眼的橘色，並強化邊框，放在最上層 zorder=3)
    if np.sum(idx_missed_anomaly) > 0:
        plt.scatter(X_pca[idx_missed_anomaly, 0], X_pca[idx_missed_anomaly, 1], alpha=1.0, s=50, color='orange', marker='o', edgecolors='black', linewidths=1.2, label='Missed Anomaly (True Anomaly, Predict Normal)', zorder=3)
        
    plt.title('PCA Plot: Normal vs. Missed Anomalies vs. Detected Anomalies\n(Showing why some True Anomalies were predicted as Normal)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'lstm_autoencoder_pca_analysis.png'), dpi=120)
    plt.close()
    
    print(f"- {os.path.join(output_dir, 'lstm_autoencoder_pca_analysis.png')}")

if __name__ == "__main__":
    main()
