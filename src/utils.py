import numpy as np


def landmarks_to_array(hand_landmarks):
    """Convert a single hand_landmarks object (21 pts) to a 63-d numpy array.
    Returns None if input is falsy.
    Normalizes coordinates so that wrist is origin and overall scale is invariant.
    """
    if hand_landmarks is None:
        return None
    # Accept either an object with a `.landmark` list (mp.solutions) or
    # a plain iterable of landmark-like objects (tasks API)
    if hasattr(hand_landmarks, 'landmark'):
        src = hand_landmarks.landmark
    else:
        src = hand_landmarks
    pts = np.array([[lm.x, lm.y, lm.z] for lm in src], dtype=np.float32)
    # Use wrist (index 0) as origin
    origin = pts[0].copy()
    pts -= origin
    # Scale normalization: divide by max distance
    max_val = np.max(np.linalg.norm(pts, axis=1))
    if max_val > 0:
        pts /= max_val
    return pts.flatten()
