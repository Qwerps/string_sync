import sys, pickle, numpy as np
sys.path.insert(0, r'c:\Users\nihre\OneDrive\Desktop\StringSync')

from training.config import FEATURES_DIR, PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO

with open(FEATURES_DIR / "test_notes.pkl", "rb") as f:
    test_notes = pickle.load(f)

feats = np.stack([s['feature'] for s in test_notes])
labels = np.stack([s['label'] for s in test_notes])

# Feature indices: 6=pitch_dev_cents, 7=onset_dev_ms, 8=dur_dev_ratio
pitch_dev = feats[:, 6]
onset_dev = feats[:, 7]
dur_dev   = feats[:, 8]

print("=== Pitch Error Analysis ===")
pitch_label = labels[:, 0]
mask_pos = pitch_label == 1
mask_neg = pitch_label == 0
print(f"Positive (pitch_error=1): {mask_pos.sum()} notes")
print(f"  pitch_dev   min={pitch_dev[mask_pos].min():.2f}  max={pitch_dev[mask_pos].max():.2f}  mean={pitch_dev[mask_pos].mean():.2f}")
print(f"  below gate({PITCH_MAJOR_CENTS:.0f}): {(np.abs(pitch_dev[mask_pos]) < PITCH_MAJOR_CENTS).sum()}")
print(f"Negative (pitch_error=0): {mask_neg.sum()} notes")
print(f"  pitch_dev   min={pitch_dev[mask_neg].min():.2f}  max={pitch_dev[mask_neg].max():.2f}  mean={pitch_dev[mask_neg].mean():.2f}")
print(f"  above gate({PITCH_MAJOR_CENTS:.0f}): {(np.abs(pitch_dev[mask_neg]) >= PITCH_MAJOR_CENTS).sum()}")

print("\n=== Rhythm Error Analysis ===")
rhythm_label = labels[:, 1]
mask_pos = rhythm_label == 1
mask_neg = rhythm_label == 0
print(f"Positive (rhythm_error=1): {mask_pos.sum()} notes")
print(f"Negative (rhythm_error=0): {mask_neg.sum()} notes")
print(f"  above gate({RHYTHM_ERROR_MS:.0f}ms): {(np.abs(onset_dev[mask_neg]) >= RHYTHM_ERROR_MS).sum()}")

print("\n=== Duration Error Analysis ===")
dur_label = labels[:, 2]
mask_pos = dur_label == 1
mask_neg = dur_label == 0
print(f"Positive (dur_error=1): {mask_pos.sum()} notes")
print(f"Negative (dur_error=0): {mask_neg.sum()} notes")
print(f"  above gate({DURATION_ERROR_RATIO:.2f}): {(np.abs(dur_dev[mask_neg]) >= DURATION_ERROR_RATIO).sum()}")
print("\nConfig thresholds:", PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO)
