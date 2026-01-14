# ISL Translator — End-to-end Sign Language to Text

Small end-to-end scaffold to collect, train and run a real-time Indian Sign Language (ISL) translator using MediaPipe landmarks and simple ML models. It supports both static and short dynamic gestures (sequence-based).

Quick steps

1. Create a Python virtual env (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Collect data with webcam:

```bash
python src/data_collect.py --label hello --seq_len 30 --samples 50
```

Press `r` to record a sequence when the countdown finishes.

4. Train:

```bash
python src/train.py
```

5. Run real-time inference:
 
```bash
python src/infer.py
```

Folders created by scripts: `data/` (raw .npz), `models/` (saved model and label encoder).

Notes
- The scaffold trains a sequence model (LSTM) if collected sequences have length >1, otherwise a static classifier (RandomForest).
- For production-quality ISL translation you should gather more labeled sequences, augment data, use stronger temporal models and language modeling for sentence construction.

License: MIT (sample code)
