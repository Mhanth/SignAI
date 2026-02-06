"""
Real-time inference: reads webcam, predicts gestures and composes simple sentences.
Requires a trained model in `models/`.
"""

import os
from collections import deque, Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import joblib

# Try to import TensorFlow if available, else skip (for sequence models)
try:
    import tensorflow as tf
    HAS_TF = True
except ModuleNotFoundError:
    HAS_TF = False

from utils import landmarks_to_array

MODELS_DIR = Path('models')


def load_model_and_encoder():
    """
    Load either sequence or static model from models/
    Returns: model_type, model, label_encoder, seq_len
    """
    le_path = MODELS_DIR / 'label_encoder.pkl'
    label_enc = joblib.load(le_path) if le_path.exists() else None
    if label_enc is None:
        raise FileNotFoundError('Missing label encoder in models/. Run train.py first.')

    # Check for sequence model (TensorFlow)
    seq_model_dir = MODELS_DIR / 'seq_model'
    if seq_model_dir.exists() and HAS_TF:
        model = tf.keras.models.load_model(str(seq_model_dir))
        model_type = 'seq'
        seq_len = model.input_shape[1] if hasattr(model.input_shape, '__iter__') else None
        return model_type, model, label_enc, seq_len

    # Check for static model (joblib)
    static_path = MODELS_DIR / 'static_clf.joblib'
    if static_path.exists():
        model = joblib.load(static_path)
        return 'static', model, label_enc, 1

    raise FileNotFoundError('No model found in models/. Run train.py first')


def run_inference(cam_id=0):
    model_type, model, label_enc, seq_len = load_model_and_encoder()
    print(f'Loaded {model_type} model; seq_len={seq_len}')

    # Initialize MediaPipe Hands
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

    cap = cv2.VideoCapture(cam_id)
    if seq_len is None:
        seq_len = 30

    buffer = deque(maxlen=seq_len)
    sentence = []
    smooth_queue = deque(maxlen=10)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        arr = None
        if res.multi_hand_landmarks:
            arr = landmarks_to_array(res.multi_hand_landmarks[0])
        buffer.append(arr if arr is not None else np.zeros(63, dtype=np.float32))

        # Predict
        pred_label = None
        if model_type == 'seq' and HAS_TF:
            if len(buffer) == seq_len:
                x = np.array(buffer)[None, ...]
                probs = model.predict(x, verbose=0)[0]
                idx = int(np.argmax(probs))
                pred_label = label_enc.inverse_transform([idx])[0]
        else:
            # static model
            last = buffer[-1]
            if last is not None:
                idx = model.predict([last.flatten()])[0]
                pred_label = label_enc.inverse_transform([int(idx)])[0]

        # Smoothing and sentence assembly
        if pred_label is not None:
            smooth_queue.append(pred_label)
            most = Counter(smooth_queue).most_common(1)[0]
            if most[1] >= (len(smooth_queue) // 2 + 1):
                word = most[0]
                if len(sentence) == 0 or sentence[-1] != word:
                    sentence.append(word)

        # Overlay text
        cv2.putText(img, 'Prediction: ' + (sentence[-1] if sentence else '-'), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.putText(img, 'Sentence: ' + ' '.join(sentence[-10:]), (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(img, "Press 'c' to clear, 'q' to quit", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow('isl-infer', img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('c'):
            sentence = []

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    run_inference()
