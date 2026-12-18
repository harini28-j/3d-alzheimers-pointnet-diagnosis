from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import numpy as np

def evaluate_predictions(y_true, y_pred, y_probs):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    sens = recall_score(y_true, y_pred, average='weighted')
    roc_auc = roc_auc_score(y_true, y_probs, multi_class='ovr')

    print(f"Accuracy    : {acc * 100:.2f}%")
    print(f"Precision   : {prec * 100:.2f}%")
    print(f"Sensitivity : {sens * 100:.2f}%")
    print(f"ROC-AUC     : {roc_auc * 100:.2f}%")

if __name__ == "__main__":
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    y_probs = np.eye(4)[y_true]
    evaluate_predictions(y_true, y_pred, y_probs)
