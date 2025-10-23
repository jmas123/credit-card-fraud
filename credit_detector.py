import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, confusion_matrix
from imblearn.over_sampling import SMOTE

import xgboost as xgb





def build_feature(credit_data : pd.DataFrame):
    data = credit_data.copy()

    feature_cols = [
        'Time', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7',
        'V8', 'V9', 'V10', 'V11', 'V12', 'V13', 'V14',
        'V15', 'V16', 'V17', 'V18', 'V19', 'V20', 'V21',
        'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28',
        'Amount'
    ]


    x = data[feature_cols]
    y = data['Class']
    return x, y

def plot_graphs(y_true, y_pred, y_pred_proba):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', ax=axes[0], cmap='Blues')
    axes[0].set_title('Confusion Matrix')
    axes[0].set_ylabel('True Label')
    axes[0].set_xlabel('Predicted Label')
    
    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    axes[1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    axes[1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('Receiver Operating Characteristic (ROC) Curve')
    axes[1].legend(loc='lower right')
    axes[1].grid(True)

    # Preicision Recall Curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    precision_score = average_precision_score(y_true, y_pred_proba)
    axes[2].plot(recall, precision, label=f'Average Precision Score = {precision_score:.2f})')
    axes[2].set_xlabel('Recall')
    axes[2].set_ylabel('Precision')
    axes[2].set_title('Precision-Recall Curve')
    axes[2].legend()
    axes[2].grid(True)
    
    plt.tight_layout()

    plt.show()
def fix_threshold(y_true, y_pred_proba, beta=2.0):
    
    fraud_count = (y_true == 1).sum()
    if fraud_count == 0:
        return 0.5, None
    
    
    thresholds = np.arange(0.05, 0.95, 0.01)
    best_score = 0
    best_threshold = 0.5
    results = []
    
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape[0] < 2 or cm.shape[1] < 2:
            continue
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        if (tp + fn) == 0:  
            continue
        if (tp + fp) == 0:  
            precision = 0
        else:
            precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        if precision + recall > 0:
            f_beta = (1 + beta**2) * (precision * recall) / ((beta**2 * precision) + recall)
        else:
            f_beta = 0 
        results.append({
            'threshold': threshold,
            'recall': recall,
            'precision': precision,
            'f_beta': f_beta,
            'false_negatives': int(fn),
            'false_positives': int(fp),
            'true_positives': int(tp),
            'true_negatives': int(tn)
        })
        
        if f_beta > best_score:
            best_score = f_beta
            best_threshold = threshold
    
    results_df = pd.DataFrame(results)
    
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(results_df['threshold'], results_df['recall'], 
                label='Recall (Fraud Caught)', marker='o')
    
    axes[0].plot(results_df['threshold'], results_df['precision'], 
                label='Precision', marker='s')
    axes[0].plot(results_df['threshold'], results_df['f_beta'], 
                label=f'F-Score', marker='^')
    axes[0].axvline(best_threshold, color='red', linestyle='--', 
                   label=f'Optimal  {best_threshold:.3f}')
    axes[0].set_xlabel('Classification Threshold')
    axes[0].set_ylabel('Score')
    axes[0].set_title('Threshold vs Performance Metrics')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    

    axes[1].plot(results_df['threshold'], results_df['false_negatives'], 
                label='False Negatives (Missed Fraud)', marker='o')
    axes[1].plot(results_df['threshold'], results_df['false_positives'], 
                label='False Positives', marker='s')
    axes[1].axvline(best_threshold, color='red', linestyle='--', 
                   label=f'Optimal = {best_threshold:.3f}')
    axes[1].set_xlabel('Classification Threshold')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Threshold vs Errors')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return best_threshold, results_df

def build_model_smote(x, y):
    x_train, x_, y_train, y_ = train_test_split(x, y, test_size=0.4, random_state=41, stratify=y)
    x_cv,  x_test, y_cv, y_test = train_test_split(x_, y_, test_size=0.5, random_state=41, stratify = y_)
    del x_, y_
    sm = SMOTE(random_state = 41)
    x_balanced, y_balanced = sm.fit_resample(x_train, y_train)
    model = xgb.XGBClassifier(objective='binary:logistic',         
        n_estimators=500,
        learning_rate=0.05, 
        max_depth=7, 
        min_child_weight=1, 
        gamma=0.1,  
        reg_alpha=0.1,  
        reg_lambda=1.0, 
        scale_pos_weight=2, 
        random_state=42,
        n_jobs=-1, 
        eval_metric='aucpr'  
    )
    model.fit(x_balanced, y_balanced)

    y_train_pred = model.predict(x_balanced)

    y_cv_pred = model.predict(x_cv)
    y_cv_proba = model.predict_proba(x_cv)[:,1]

    y_test_pred = model.predict(x_test)
    y_test_proba = model.predict_proba(x_test)[:,1]
  
    print("Accuracy:", accuracy_score(y_cv, y_cv_pred))
    print(classification_report(y_cv, y_cv_pred))

    


    return y_cv, y_cv_pred, y_cv_proba

if __name__ == "__main__":
    data = pd.read_csv("creditcard.csv")

    x, y = build_feature(data)
    y_cv, y_cv_pred, y_cv_proba =build_model_smote(x, y)
    plot_graphs(y_cv, y_cv_pred, y_cv_proba)
    fix_threshold(y_cv, y_cv_proba)
    optimal_threshold, threshold_results = fix_threshold(y_cv, y_cv_proba, beta=2.0)

    if threshold_results is None:
        optimal_threshold = 0.5
    else:
        y_cv_pred_optimized = (y_cv_proba >= optimal_threshold).astype(int)
        
        print(f"CV SET PERFORMANCE (Optimized Threshold for recall = {optimal_threshold:.3f})")
        print(classification_report(y_cv, y_cv_pred_optimized))
        
        plot_graphs(y_cv, y_cv_pred_optimized, y_cv_proba)

