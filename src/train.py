"""Train a classifier from data/*.npz files.
Supports sequence LSTM training if sequences have length >1, otherwise trains RandomForest on single-frame data.
"""
import os
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


DATA_DIR = Path('data')
MODELS_DIR = Path('models')
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    files = list(DATA_DIR.glob('*.npz'))
    X = []
    y = []
    for f in files:
        d = np.load(f)
        arr = d['data']
        label_raw = d['label']
        if isinstance(label_raw, np.ndarray):
            try:
                label = label_raw.item()
            except ValueError:
                label = label_raw
        else:
            label = label_raw
        label = str(label)
        X.append(arr)
        y.append(label)
    return X, y


def train():
    X, y = load_data()
    if len(X) == 0:
        print('No data found in data/ — run data_collect.py first')
        return
    # Determine if sequences or single frames
    seq_lens = [int(x.shape[0]) for x in X]
    unique_lens = set(seq_lens)
    label_enc = LabelEncoder()
    y_enc = label_enc.fit_transform(y)
    joblib.dump(label_enc, MODELS_DIR / 'label_encoder.pkl')
    print('Labels:', label_enc.classes_)

    if max(unique_lens) > 1:
        if len(unique_lens) > 1:
            print('Found mixed sequence lengths:', sorted(unique_lens))
            print('Please collect sequences with consistent length before training.')
            return
        # Train LSTM on sequences — assume equal lengths
        # Import TensorFlow lazily so static-only installs don't require tensorflow
        try:
            import tensorflow as tf
        except Exception as e:
            print('TensorFlow is required to train sequence models but is not available:', e)
            return

        seq_len = seq_lens[0]
        X_arr = np.stack(X)  # shape (samples, seq_len, feat)
        print('Training LSTM on', X_arr.shape)
        num_classes = len(label_enc.classes_)
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=X_arr.shape[1:]),
            tf.keras.layers.Masking(mask_value=0.0),
            tf.keras.layers.LSTM(64, return_sequences=False),
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        X_train, X_val, y_train, y_val = train_test_split(X_arr, y_enc, test_size=0.15, random_state=42)
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=25, batch_size=16)
        model.save(MODELS_DIR / 'seq_model')
        print('Saved LSTM to models/seq_model')
    else:
        # static frames — take first frame of each sample
        X_flat = np.stack([x[0].flatten() for x in X])
        print('Training RandomForest on', X_flat.shape)
        X_train, X_val, y_train, y_val = train_test_split(X_flat, y_enc, test_size=0.15, random_state=42)
        clf = RandomForestClassifier(n_estimators=200)
        clf.fit(X_train, y_train)
        acc = clf.score(X_val, y_val)
        joblib.dump(clf, MODELS_DIR / 'static_clf.joblib')
        print(f'Saved RandomForest to models/static_clf.joblib (val_acc={acc:.3f})')


if __name__ == '__main__':
    train()
