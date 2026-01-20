import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ==========================================
# KONFIGURASI
# ==========================================
DATASET_FOLDER = 'UCI HAR Dataset'
LABELS = ['WALKING', 'WALKING_UPSTAIRS', 'WALKING_DOWNSTAIRS', 'SITTING', 'STANDING', 'LAYING']

# Atur gaya plot
sns.set(style="whitegrid")

# ==========================================
# 1. FUNGSI LOAD DATA (STATISTIK & RAW)
# ==========================================

def load_feature_data(folder):
    """Memuat data fitur statistik (561 fitur) untuk Random Forest."""
    print("\n[1/5] Memuat Data Fitur Statistik...")
    try:
        # Load nama fitur
        # KODE BARU (Benar)
        features = pd.read_csv(os.path.join(folder, 'features.txt'), sep=r'\s+', header=None, names=['index', 'name'])
        feature_names = features['name'].values
        
        data = {}
        for split in ['train', 'test']:
            print(f"   -> Loading {split} set...")
            X = pd.read_csv(os.path.join(folder, split, f'X_{split}.txt'), delim_whitespace=True, header=None)
            y = pd.read_csv(os.path.join(folder, split, f'y_{split}.txt'), delim_whitespace=True, header=None, names=['activity_id'])
            
            # Gabungkan X dan y
            X.columns = feature_names
            data[f'X_{split}'] = X
            data[f'y_{split}'] = y['activity_id'] # Label angka 1-6
            
        return data['X_train'], data['y_train'], data['X_test'], data['y_test']
    except FileNotFoundError:
        print(f"ERROR: Folder '{folder}' tidak ditemukan. Pastikan path benar.")
        return None, None, None, None

def load_raw_signals(folder):
    """Memuat sinyal mentah (Inertial Signals) untuk LSTM."""
    print("\n[2/5] Memuat Data Sinyal Mentah (Inertial Signals)...")
    
    def load_group(split):
        path = os.path.join(folder, split, 'Inertial Signals')
        files = [
            f'body_acc_x_{split}.txt', f'body_acc_y_{split}.txt', f'body_acc_z_{split}.txt',
            f'body_gyro_x_{split}.txt', f'body_gyro_y_{split}.txt', f'body_gyro_z_{split}.txt',
            f'total_acc_x_{split}.txt', f'total_acc_y_{split}.txt', f'total_acc_z_{split}.txt'
        ]
        
        loaded_signals = []
        for f in files:
            filepath = os.path.join(path, f)
            df = pd.read_csv(filepath, delim_whitespace=True, header=None)
            loaded_signals.append(df.values)
            
        # Stack menjadi (Samples, TimeSteps, Channels)
        return np.dstack(loaded_signals)

    try:
        X_train = load_group('train')
        X_test = load_group('test')
        
        # Load labels lagi untuk memastikan sinkron (dikurangi 1 agar jadi 0-5 untuk Keras)
        y_train = pd.read_csv(os.path.join(folder, 'train', 'y_train.txt'), delim_whitespace=True, header=None).values.flatten() - 1
        y_test = pd.read_csv(os.path.join(folder, 'test', 'y_test.txt'), delim_whitespace=True, header=None).values.flatten() - 1
        
        # One-hot encoding
        y_train_hot = to_categorical(y_train)
        y_test_hot = to_categorical(y_test)
        
        print(f"   -> Raw Data Shape: {X_train.shape}")
        return X_train, y_train_hot, X_test, y_test_hot
    except Exception as e:
        print(f"ERROR saat memuat raw data: {e}")
        return None, None, None, None

# ==========================================
# 2. EDA & VISUALISASI
# ==========================================

def perform_eda(y_train):
    print("\n[3/5] Menampilkan EDA (Tutup window grafik untuk lanjut)...")
    plt.figure(figsize=(10, 5))
    
    # Mapping label angka ke nama
    y_series = pd.Series(y_train).map({1:'WALKING', 2:'UPSTAIRS', 3:'DOWNSTAIRS', 4:'SITTING', 5:'STANDING', 6:'LAYING'})
    
    sns.countplot(x=y_series, palette='viridis', order=y_series.value_counts().index)
    plt.title('Distribusi Aktivitas (Training Set)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

# ==========================================
# 3. TRAINING RANDOM FOREST
# ==========================================

def train_random_forest(X_train, y_train, X_test, y_test):
    print("\n[4/5] Melatih Random Forest (Machine Learning Klasik)...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"   -> RF Accuracy: {acc:.4f}")
    return acc, f1, y_pred

# ==========================================
# 4. TRAINING LSTM
# ==========================================

def train_lstm(X_train, y_train, X_test, y_test):
    print("\n[5/5] Melatih LSTM (Deep Learning)...")
    
    # Arsitektur Model
    n_timesteps, n_features, n_outputs = X_train.shape[1], X_train.shape[2], y_train.shape[1]
    
    model = Sequential()
    model.add(LSTM(100, input_shape=(n_timesteps, n_features)))
    model.add(Dropout(0.5))
    model.add(Dense(100, activation='relu'))
    model.add(Dense(n_outputs, activation='softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    # Training
    # Epochs diset ke 5 agar tidak terlalu lama saat dicoba, naikkan ke 15-20 untuk hasil maksimal
    history = model.fit(X_train, y_train, epochs=5, batch_size=64, validation_data=(X_test, y_test), verbose=1)
    
    # Evaluasi
    _, acc = model.evaluate(X_test, y_test, verbose=0)
    
    # Prediksi untuk F1 Score
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1) # Kembali ke integer 0-5
    
    # Konversi one-hot y_test kembali ke integer untuk perhitungan F1
    y_true = np.argmax(y_test, axis=1)
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"   -> LSTM Accuracy: {acc:.4f}")
    return acc, f1, model

# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # 1. Load Data Fitur
    X_train_f, y_train_f, X_test_f, y_test_f = load_feature_data(DATASET_FOLDER)
    
    if X_train_f is not None:
        # 2. EDA
        perform_eda(y_train_f)
        
        # 3. Random Forest
        rf_acc, rf_f1, rf_preds = train_random_forest(X_train_f, y_train_f, X_test_f, y_test_f)
        
        # 4. Load Data Raw & Train LSTM
        X_train_r, y_train_r, X_test_r, y_test_r = load_raw_signals(DATASET_FOLDER)
        
        if X_train_r is not None:
            lstm_acc, lstm_f1, lstm_model = train_lstm(X_train_r, y_train_r, X_test_r, y_test_r)
            
            # 5. Hasil Akhir Komparasi
            print("\n" + "="*40)
            print("HASIL PERBANDINGAN AKHIR")
            print("="*40)
            results = pd.DataFrame({
                'Model': ['Random Forest', 'LSTM'],
                'Input Type': ['Statistical Features', 'Raw Signals'],
                'Accuracy': [rf_acc, lstm_acc],
                'F1 Score': [rf_f1, lstm_f1]
            })
            print(results)
            
            # Plot Perbandingan
            plt.figure(figsize=(8, 5))
            sns.barplot(x='Model', y='Accuracy', data=results, palette='magma')
            plt.ylim(0.8, 1.0)
            plt.title("Model Comparison: RF vs LSTM")
            plt.show()
            
            print("\nProgram Selesai.")