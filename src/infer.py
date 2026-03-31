import os
from collections import deque, Counter
from pathlib import Path
import cv2
import importlib
import numpy as np
import joblib

from utils import landmarks_to_array

# Detect TensorFlow availability (optional)
try:
    import tensorflow as tf
    HAS_TF = True
except Exception:
    tf = None
    HAS_TF = False

MODELS_DIR = Path('models')

# NOTE: 

def load_model_and_encoder():
   
    le_path = MODELS_DIR / 'label_encoder.pkl'
    label_enc = joblib.load(le_path) if le_path.exists() else None
    if label_enc is None:
        # Fallback dummy encoder so inference still returns readable labels
        class _DummyLE:
            def inverse_transform(self, arr):
                return [str(int(a)) for a in arr]
        label_enc = _DummyLE()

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

    # Prefer the newer MediaPipe Tasks API if available and a model is provided
    use_tasks = False
    tasks_landmarker = None

    # Lazy attempt to import Tasks API (may pull TensorFlow). We handle failures
    # and fall back to the legacy solutions API.
    try:
        from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker
        from mediapipe.tasks.python.vision.core import image as mp_image
        HAS_TASKS = True
    except Exception:
        HandLandmarker = None
        mp_image = None
        HAS_TASKS = False

    if HAS_TASKS:
        task_model = MODELS_DIR / 'hand_landmarker.task'
        if task_model.exists():
            try:
                tasks_landmarker = HandLandmarker.create_from_model_path(str(task_model))
                use_tasks = True
                print('Using MediaPipe Tasks API with', task_model)
            except Exception as e:
                print('Failed to create HandLandmarker from', task_model, e)

    if not use_tasks:
        # Initialize classic mp.solutions.hands (fallback) via importlib to avoid
        # importing mediapipe (and its Tasks subpackage) at module import time.
        try:
            mp_solutions = importlib.import_module('mediapipe.solutions')
            mp_hands = mp_solutions.hands
        except Exception:
            print('\nERROR: your installed MediaPipe does not expose the legacy `mp.solutions` API.')
            print('Either install a compatible MediaPipe release:')
            print('  pip install "mediapipe==0.8.10"')
            print('or place a Task model at models/hand_landmarker.task and re-run to use the Tasks API.')
            return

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
        if use_tasks:
            # Tasks API: result is HandLandmarkerResult with `hand_landmarks` attribute
            mp_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            try:
                mp_image_obj = mp_image.Image(mp_image.ImageFormat.SRGB, mp_img.astype(np.uint8))
                res = tasks_landmarker.detect(mp_image_obj)
                if res.hand_landmarks:
                    arr = landmarks_to_array(res.hand_landmarks[0])
            except Exception as e:
                arr = None
        else:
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
