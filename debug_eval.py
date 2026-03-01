import sys, pickle, numpy as np
sys.path.insert(0, r'c:\Users\nihre\OneDrive\Desktop\StringSync')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from training.config import FEATURES_DIR, MODELS_DIR, MODEL_A_INPUT_DIM, MODEL_A_HIDDEN_DIMS, DROPOUT, PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO
from training.models import NoteErrorClassifier
import torch

print(f"Config thresholds: pitch={PITCH_MAJOR_CENTS}, rhythm={RHYTHM_ERROR_MS}, dur={DURATION_ERROR_RATIO}")

# Load test notes
with open(FEATURES_DIR / "test_notes.pkl", "rb") as f:
    test_notes = pickle.load(f)
with open(FEATURES_DIR / "val_notes.pkl", "rb") as f:
    val_notes = pickle.load(f)

feat_mean = np.load(str(MODELS_DIR / "feature_mean.npy"))
feat_std  = np.load(str(MODELS_DIR / "feature_std.npy"))

model_a = NoteErrorClassifier(input_dim=MODEL_A_INPUT_DIM, hidden_dims=MODEL_A_HIDDEN_DIMS, dropout=DROPOUT)
model_a.load_state_dict(torch.load(str(MODELS_DIR / "model_a_best.pt"), map_location="cpu", weights_only=True))

dev_gates_cfg = (PITCH_MAJOR_CENTS, RHYTHM_ERROR_MS, DURATION_ERROR_RATIO)
print(f"Gates: {dev_gates_cfg}")

from training.step4_evaluate import _find_optimal_thresholds, evaluate_model_a
thresholds = _find_optimal_thresholds(model_a, val_notes, feat_mean, feat_std, dev_gates=dev_gates_cfg)
print(f"Optimised thresholds: {thresholds}")
metrics = evaluate_model_a(model_a, test_notes, feat_mean, feat_std, thresholds, dev_gates=dev_gates_cfg)
print("\nFinal per-label metrics:")
for k in ['pitch_error', 'rhythm_error', 'duration_error']:
    m = metrics[k]
    print(f"  {k}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} FPR={m['fpr']:.3f}")
