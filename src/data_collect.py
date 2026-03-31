"""Data collection utility.
Records fixed-length landmark sequences and saves them to `data/` as .npz files.
"""
import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from collections import deque

import cv2
import importlib
import numpy as np

from utils import landmarks_to_array


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def record_sequence(label, seq_len, samples, cam_id=0):
    ensure_dir("data")
    try:
        mp_solutions = importlib.import_module('mediapipe.solutions')
        mp_hands = mp_solutions.hands
    except Exception:
        print('\nERROR: your installed MediaPipe does not expose the legacy `mp.solutions` API.')
        print('Either install a compatible MediaPipe release:')
        print('  pip install "mediapipe==0.8.10"')
        return

    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
    cap = cv2.VideoCapture(cam_id)

    collected = 0
    print("Press 'r' to record one sequence. Press 'q' to quit.")
    while collected < samples:
        ret, frame = cap.read()
        if not ret:
            break
        image = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0]
            arr = landmarks_to_array(lm)
            cv2.putText(image, "Hand detected", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0),2)
        else:
            arr = None
            cv2.putText(image, "No hand", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255),2)

        cv2.imshow("record", image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            # countdown
            for c in range(3,0,-1):
                ret, frame = cap.read()
                if not ret:
                    break
                img = cv2.flip(frame,1)
                cv2.putText(img, f"Recording in {c}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,0),3)
                cv2.imshow("record", img)
                cv2.waitKey(700)
            # record seq_len frames
            seq = []
            print(f"Recording sequence for label={label}")
            while len(seq) < seq_len:
                ret, frame = cap.read()
                if not ret:
                    break
                img = cv2.flip(frame,1)
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if res.multi_hand_landmarks:
                    lm = res.multi_hand_landmarks[0]
                    arr = landmarks_to_array(lm)
                    seq.append(arr)
                    cv2.putText(img, f"Rec {len(seq)}/{seq_len}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0),3)
                else:
                    cv2.putText(img, f"No hand {len(seq)}/{seq_len}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255),3)
                cv2.imshow("record", img)
                cv2.waitKey(1)
            # if collected full sequence
            if len(seq) == seq_len:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = f"data/{label}_{timestamp}.npz"
                np.savez_compressed(fname, data=np.array(seq), label=label)
                collected += 1
                print(f"Saved {fname} ({collected}/{samples})")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--label', required=True)
    p.add_argument('--seq_len', type=int, default=30)
    p.add_argument('--samples', type=int, default=20)
    p.add_argument('--cam', type=int, default=0)
    args = p.parse_args()
    record_sequence(args.label, args.seq_len, args.samples, cam_id=args.cam)
