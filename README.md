# Tennessee Eastman (TE) Process Fault Detection & Diagnosis

本專案旨在利用機器學習與深度學習技術，針對田納西伊斯曼（Tennessee Eastman, TE）化工製程資料集進行異常檢測（Anomaly Detection）與故障診斷（Fault Classification）。專案包含了從資料前處理、探索性資料分析（EDA）到模型建構、超參數調優及視覺化結果的完整流程。

## 目錄結構與檔案說明

### 📜 核心程式碼 (Scripts & Notebooks)
- **`rdata_to_csv.py`**：資料轉換工具。負責將原始的 TE 資料集（可能是 `.RData` 格式）轉換並整理成 CSV 檔案。
- **`EDA.py`**：探索性資料分析與基礎建模。包含資料正規化、特徵篩選、資料關聯性分析，以及使用多種傳統機器學習演算法（如 SVC、DecisionTree、RandomForest、XGBoost、GaussianNB、KNN）進行建模與評估整合的腳本。
- **`LSTM.py`**：LSTM 故障分類模型。建構用來分類具體故障類型的深度學習序列模型。包含了利用 Keras Tuner 進行超參數搜尋、模型權重儲存與讀取（`lstm_model.keras`），以及使用 PCA 與 t-SNE 視覺化 LSTM 特徵空間的高階功能。
- **`autoencoder.py`**：LSTM-Autoencoder 異常檢測器。以「正常/異常」二元分類為主的非監督/半監督模型，負責捕捉微小的時序異常狀態，並結合 PCA 模組對誤判樣本進行診斷。


### 📁 目錄 (Directories)
- **`data/`**：存放 TE 原始資料集與轉換後的 CSV 訓練、測試資料（例如 `fault_free_training.csv` 等）。
- **`keras_tuner_dir/`**：存放由 Keras Tuner 自動搜索超參數過程中所產生的日誌、模型檢查點與最佳參數設定。

### 📊 視覺化結果與分析圖表 (Visualizations)
本專案自動產出多方面的圖表以輔助分析：
1. **探索性分析 (EDA)**:
   - `heatmap_simulationRun_1.png`：特徵欄位關聯性熱力圖。
   - `kde_faults_0_to_20_sns.png`：各特徵對於不同故障的機率密度分佈（KDE 圖）。
   - `fault1_vs_baseline_plot.png`：基準正常狀態與特定故障之間的時間序列比對。

2. **模型評估與混淆矩陣 (Model Evaluation)**:
   - `models_confusion_matrices.png`：多種基礎模型的混淆矩陣大合集。
   - `lstm_standalone_confusion_matrix.png`：LSTM 分類專用的混淆矩陣圖。
   - `autoencoder_confusion_matrix.png` & `lstm_autoencoder_confusion_matrix.png`：自編碼器異常檢測器的評估矩陣。
   - `y_true_vs_y_pred_comparison.png`：真實標籤與模型預測標籤的時間軸對比圖，用於檢測「偵測延遲時間（Detection Delay）」。

3. **維度縮減與分佈視覺化 (Latent Space & Error Distributions)**:
   - `lstm_tsne_visualization.png`：抽出 LSTM 高階特徵後，利用 PCA + t-SNE 降維至 2D 所繪製的各類故障分佈叢集圖。
   - `lstm_autoencoder_pca_analysis.png`：用來分析 Autoencoder 誤判歸因的 PCA 視覺化分析。
   - `autoencoder_mse_distribution.png` & `lstm_autoencoder_mse_distribution.png`：正常與異常資料的均方誤差（MSE、Reconstruction Error）分佈圖，用以界定異常閥值。

### 💾 模型儲存檔 (Models)
- **`lstm_model.keras`**：經過訓練與參數調優後保存的 LSTM 模型，以便後續測試資料直接載入評估，節省重複訓練時間。

---

## 🚀 快速開始

1. **環境準備**：請確認您已安裝必要的 Python 套件（以 `pandas`、`numpy`、`scikit-learn`、`tensorflow/keras`、`seaborn`、`matplotlib`、`keras_tuner` 等為主）。
2. **資料轉換**：若沒有現成 CSV 檔，可先執行 `python rdata_to_csv.py` 產出訓練資料。
3. **基礎分析與建模**：執行 `python EDA.py` 開始資料清洗並檢視傳統機器學習表現。
4. **深度學習分類**：執行 `python LSTM.py`，它會自動讀取或重新訓練最佳的模型對各種故障進行分類，並輸出詳細特徵壓縮分佈（t-SNE 圖）。
5. **異常偵測**：若目的是發掘二元異常現象，可執行 `python autoencoder.py` 訓練基於重構誤差的 LSTM-Autoencoder。
