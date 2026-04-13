import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Load data
print("Loading data...")
df_free = pd.read_csv('data/fault_free_training.csv')
df_faulty = pd.read_csv('data/faulty_training.csv')

# Merge data
df = pd.concat([df_free, df_faulty], ignore_index=True)

# Identify target variables
variables = [col for col in df.columns if col.startswith('xmeas_') or col.startswith('xmv_')]

# --- Part 1: 6 Sigma Control Charts ---
# print("Generating control charts...")
# # Baseline data (faultNumber=0, simulationRun=1)
# df_baseline = df[(df['faultNumber'] == 0) & (df['simulationRun'] == 1)]
# # Target data (faultNumber=1, simulationRun=1)
# df_fault1 = df[(df['faultNumber'] == 1) & (df['simulationRun'] == 1)]

# # Calculate baseline stats
# stats = {}
# for var in variables:
#     stats[var] = {
#         'mean': df_baseline[var].mean(),
#         'std': df_baseline[var].std()
#     }

# # Plot separately and save into a grid image
# fig_6sigma, axes_6sigma = plt.subplots(13, 4, figsize=(24, 40))
# fig_6sigma.tight_layout(pad=6.0)
# axes_6sigma = axes_6sigma.flatten()

# for i, var in enumerate(variables):
#     ax = axes_6sigma[i]
    
#     # Plot fault 1 data
#     ax.plot(df_fault1['sample'], df_fault1[var], color='blue', linewidth=1.2, label='Fault=1' if i==0 else '_nolegend_')
    
#     # Retrieve baseline mean and std
#     mean_val = stats[var]['mean']
#     std_val = stats[var]['std']
    
#     # Plot baseline limits
#     ax.axhline(mean_val, color='black', linestyle='-', linewidth=1.5, label='Control Mean' if i==0 else '_nolegend_')
#     ax.axhline(mean_val + 3*std_val, color='red', linestyle='--', linewidth=1.5, label='+3 Std' if i==0 else '_nolegend_')
#     ax.axhline(mean_val - 3*std_val, color='red', linestyle='--', linewidth=1.5, label='-3 Std' if i==0 else '_nolegend_')
    
#     ax.set_title(var)
#     ax.set_xlabel('sample')
#     ax.set_ylabel('value')

# # Use only one global figure legend instead of 52 of them
# handles, labels = axes_6sigma[0].get_legend_handles_labels()
# fig_6sigma.legend(handles, labels, loc='upper right', fontsize=16)

# # Save the figure
# fig_6sigma.savefig('fault1_vs_baseline_plot.png', dpi=100)
# plt.close(fig_6sigma)
# print("\nPlots have been saved to 'fault1_vs_baseline_plot.png'.")

# --- Part 2: Heatmap ---
# Filter for simulationRun == 1
df_sim1 = df[df['simulationRun'] == 1]

print("Calculating correlation matrix for 52 variables...")
# Compute correlation matrix
corr_matrix = df_sim1[variables].corr()

# Create a mask to only show the lower triangle
# mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

# print("Generating heatmap...")
# # Make the figure larger so annotations can fit
# fig_heatmap = plt.figure(figsize=(40, 36))
# sns.heatmap(
#     corr_matrix, 
#     mask=mask,
#     cmap='coolwarm', 
#     center=0, 
#     annot=True, 
#     fmt='.2f',
#     annot_kws={"size": 7},
#     vmin=-1, 
#     vmax=1,
#     square=True,
#     linewidths=.5
# )
# plt.title('Correlation Heatmap for simulationRun=1 (All Faults)', fontsize=32)
# plt.xticks(rotation=90, fontsize=10)
# plt.yticks(rotation=0, fontsize=10)
# plt.tight_layout()

# # Save the figure
# fig_heatmap.savefig('heatmap_simulationRun_1.png', dpi=150)
# plt.close(fig_heatmap)
# print("\nHeatmap has been saved to 'heatmap_simulationRun_1.png'.")

# --- Part 3: KDE Plots ---
# Filter for simulationRun == 1 and faultNumber between 0 and 20
# df_sim1_kde = df[(df['simulationRun'] == 1) & (df['faultNumber'].between(0, 20))]

# print("Generating KDE plots for each variable using seaborn...")
# # Plot KDE into a grid image
# fig_kde, axes_kde = plt.subplots(13, 4, figsize=(24, 40))
# fig_kde.tight_layout(pad=6.0)
# axes_kde = axes_kde.flatten()

# for i, var in enumerate(variables):
#     ax = axes_kde[i]
#     try:
#         sns.kdeplot(
#             data=df_sim1_kde, 
#             x=var, 
#             hue='faultNumber', 
#             palette='tab20', 
#             ax=ax, 
#             common_norm=False, 
#             linewidth=1.2,
#             legend=False
#         )
#     except Exception:
#         ax.text(0.5, 0.5, 'KDE Error', ha='center', va='center')
#     ax.set_title(var)

# # Save the figure
# fig_kde.savefig('kde_faults_0_to_20_sns.png', dpi=100)
# plt.close(fig_kde)
# print("\nPlots have been saved to 'kde_faults_0_to_20_sns.png'.")

# --- Part 4: Drop Highly Correlated Variables ---
print("\nIdentifying variables with correlation > 0.9 to remove...")
# We use the absolute value of the correlation matrix
corr_abs = corr_matrix.abs()
# Select upper triangle of correlation matrix
upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
# Find features with correlation greater than 0.9
to_drop = [column for column in upper.columns if any(upper[column] > 0.9)]
print(f"Variables dropped: {to_drop}")

# Update dataframe and variables list
df.drop(columns=to_drop, inplace=True)
variables = [v for v in variables if v not in to_drop]
print(f"Remaining variables count: {len(variables)}")

# --- Part 5: Filter Rows by Specific Conditions ---
print("\nFiltering rows from DataFrame...")
# 1. choose simulationRun, sample > 20
mask_run_sample = df['simulationRun'].between(1, 5) & (df['sample'] > 20)
df_filtered = df[mask_run_sample]

# 2. Exclude faultNumber 3, 9, 15
mask_exclude_faults = ~df_filtered['faultNumber'].isin([3, 9, 15])
df = df_filtered[mask_exclude_faults].reset_index(drop=True)

print(f"Final dataset shape after filtering rows and columns: {df.shape}")

# --- Part 6: Scaling and Label Encoding ---
from sklearn.preprocessing import StandardScaler, LabelEncoder

print("\nPerforming Scaling and Label Encoding...")
# Variables list currently corresponds to the surviving features from xmeas_1 ~ xmv_11
X = df[variables]
y = df['faultNumber']

# Apply StandardScaler to X
scaler = StandardScaler()
df[variables] = scaler.fit_transform(X)

# Apply LabelEncoder to y
encoder = LabelEncoder()
df['faultNumber'] = encoder.fit_transform(y)

print("StandardScaler applied to features and LabelEncoder applied to faultNumber.")
# Now 'df' contains the fully preprocessed data (ready for ML models like XGBoost).

# --- Part 7: Model Training and Evaluation ---
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import keras_tuner as kt

print("\nSplitting data into train and test sets (test_size=0.2)...")
X_final = df[variables]
y_final = df['faultNumber']

X_train, X_test, y_train, y_test = train_test_split(X_final, y_final, test_size=0.2, random_state=42)

print("Initializing models...")
models = {
    'SVC': SVC(random_state=42),
    'DecisionTree': DecisionTreeClassifier(random_state=42),
    'RandomForest': RandomForestClassifier(random_state=42),
    'GaussianNB': GaussianNB(),
    'KNeighborsClassifier': KNeighborsClassifier(),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)
}

print("\nStarting Keras Tuner Random Search for DNN...")
# Clear any previous graph/session state (Modern TF2.x / Keras 3 best practice)
tf.keras.backend.clear_session()

# We use input shape from X_train
input_dim = X_train.shape[1]
num_classes = len(np.unique(y_train))

def build_model(hp):
    model = keras.Sequential()
    model.add(keras.Input(shape=(input_dim,)))
    
    # Hidden layer 1
    hp_units1 = hp.Int('units_1', min_value=32, max_value=256, step=32)
    model.add(layers.Dense(units=hp_units1, activation='relu'))
    
    # Hidden layer 2
    hp_units2 = hp.Int('units_2', min_value=32, max_value=256, step=32)
    model.add(layers.Dense(units=hp_units2, activation='relu'))
    
    # Output layer
    model.add(layers.Dense(num_classes, activation='softmax'))
    
    # Optimizer and learning rate
    hp_lr = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=hp_lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# Set up Random Search Tuner
tuner = kt.RandomSearch(
    build_model,
    objective='val_accuracy',
    max_trials=5,
    executions_per_trial=1,
    directory='keras_tuner_dir',
    project_name='dnn_fault_classification',
    overwrite=True
)

# Perform hyperparameter search
tuner.search(X_train, y_train, epochs=10, validation_split=0.2, verbose=0)
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
print(f"Optimal units for layer 1: {best_hps.get('units_1')}")
print(f"Optimal units for layer 2: {best_hps.get('units_2')}")
print(f"Optimal learning rate: {best_hps.get('learning_rate')}")

print("\nTraining final DNN model with optimal hyperparameters...")
dnn_model = tuner.hypermodel.build(best_hps)
dnn_model.fit(X_train, y_train, epochs=30, validation_split=0.2, verbose=0)

# Wrapper to fit scikit-learn interface
class KerasWrapper:
    def __init__(self, model):
        self.model = model
    def fit(self, X, y):
        # Already trained
        pass
    def predict(self, X):
        return np.argmax(self.model.predict(X, verbose=0), axis=1)

# Add DNN to the dictionary of models
models['DNN'] = KerasWrapper(dnn_model)

print("\nTraining and evaluating models (and plotting confusion matrices)...")
# Number of models is 7, we can use a 3x3 grid
fig_cm, axes_cm = plt.subplots(3, 3, figsize=(20, 18))
axes_cm = axes_cm.flatten()

for i, (name, model) in enumerate(models.items()):
    # Train the model (does nothing for DNN since it's already trained)
    model.fit(X_train, y_train)
    # Predict on test set
    y_pred = model.predict(X_test)
    # Calculate accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    
    # Calculate and plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes_cm[i], cbar=False)
    axes_cm[i].set_title(f"{name}\nAccuracy: {acc:.4f}", fontsize=14)
    axes_cm[i].set_xlabel("Predicted Label")
    axes_cm[i].set_ylabel("True Label")

# Hide any unused subplots
for j in range(len(models), len(axes_cm)):
    axes_cm[j].set_visible(False)

plt.tight_layout()
fig_cm.savefig('models_confusion_matrices.png', dpi=120)
plt.close(fig_cm)
print("\nConfusion matrices have been saved to 'models_confusion_matrices.png'.")
