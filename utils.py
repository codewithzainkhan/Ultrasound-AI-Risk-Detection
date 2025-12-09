
import numpy as np
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
import torch

def compute_metrics(y_true, y_prob, thresh=0.5):
    from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
    y_pred = (y_prob>=thresh).astype(int)
    return {
        'auc': roc_auc_score(y_true, y_prob),
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred)
    }
