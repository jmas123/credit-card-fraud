# Credit Card Fraud Detection

A machine learning project for detecting fraudulent credit card transactions using XGBoost with optimized threshold tuning.

## 📋 Project Overview

This project implements a sophisticated fraud detection system that:
- Achieves **85.7% recall** (catches 84 out of 98 frauds)
- Maintains **87.5% precision** (low false alarm rate)
- Uses **threshold optimization** to balance business costs
- Handles **highly imbalanced data** (0.17% fraud rate)

## 🎯 Key Features

- **XGBoost Classifier** with optimized hyperparameters
- **SMOTE (Synthetic Minority Over-sampling)** for handling class imbalance
- **Automated Threshold Optimization** using F-beta score (β=2)
- **Comprehensive Visualizations** including:
  - Confusion matrices
  - ROC curves
  - Precision-Recall curves
  - Threshold analysis plots
- **Feature importance analysis**

## 📊 Performance Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **Recall** | 82-86% | Percentage of frauds detected |
| **Precision** | 80-90% | Accuracy of fraud predictions |
| **F2-Score** | 0.8 | Balanced metric favoring recall |
| **ROC-AUC** | 0.98 | Overall discrimination ability |
| **Optimal Threshold** | 0.20 | Optimized decision boundary |
| **False Positives** | 12 / 56,863 | Low false alarm rate (0.02%) |
| **False Negatives** | 14 / 98 | Missed frauds (14.3%) |

## 🚀 Getting Started

### Installation

1. **Clone the repository** (or download the files)
```bash
git clone https://github.com/jmas123/credit-card-fraud.git
cd credit-card-fraud
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv

# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Dataset

Download the Credit Card Fraud Detection dataset from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the project root directory.

**Dataset Details:**
- 284,807 transactions
- 492 frauds (0.17%)
- 28 PCA-transformed features (V1-V28)
- Time and Amount features
- Binary classification (0 = legitimate, 1 = fraud)

## 💻 Usage

### Basic Usage

Run the fraud detection model:

```bash
python credit_detector.py
```

This will:
1. Load and preprocess the data
2. Train the XGBoost model with SMOTE
3. Evaluate performance on validation set
4. Find optimal classification threshold
5. Generate visualization plots
6. Display comprehensive metrics

### Expected Output

```
Loading data and building features...
Training optimized XGBoost model...

Class distribution after SMOTE:
Class 0: 170000
Class 1: 85000

### Customization

#### Adjust Beta Value (Recall vs Precision Priority)

The **beta parameter** in F-beta score controls how much you prioritize catching fraud (recall) versus minimizing false alarms (precision). This is crucial for aligning the model with your business needs.

**Understanding Beta:**
- **β < 1**: Precision is more important (minimize false alarms)
- **β = 1**: Equal importance (standard F1-score)
- **β > 1**: Recall is more important (catch more fraud)


**When β = 2** (default in this project):
- Recall is weighted **2x more** than precision
- Good for fraud detection where missing fraud is very costly
- Optimizes for catching more frauds while accepting some false alarms

**Choosing Your Beta Value:**

```python
# In credit_detector.py, modify the beta parameter:

# β = 0.5: Precision is 2x more important than recall
# Use when: False alarms are very costly (e.g., VIP customers, premium cards)
# Example: Banking app where blocking legitimate transactions damages brand
optimal_threshold, threshold_results = fix_threshold(y_cv, y_cv_proba, beta=0.5)

# β = 1.0: Balanced approach (F1-score)
# Use when: Equal cost for false alarms and missed fraud
# Example: General-purpose fraud detection with standard risk tolerance
optimal_threshold, threshold_results = fix_threshold(y_cv, y_cv_proba, beta=1.0)

# β = 2.0: Recall is 2x more important (DEFAULT - RECOMMENDED)
# Use when: Missing fraud is 2x more costly than false alarms
# Example: High-value transactions where fraud losses are significant
optimal_threshold, threshold_results = fix_threshold(y_cv, y_cv_proba, beta=2.0)

# β = 3.0: Recall is 3x more important
# Use when: Must catch almost all fraud, false alarms are acceptable
# Example: High-risk merchants, gambling sites, cryptocurrency exchanges
optimal_threshold, threshold_results = fix_threshold(y_cv, y_cv_proba, beta=3.0)
```

## 🔍 Model Details

### Algorithm: XGBoost

**Why XGBoost?**
- Superior performance on imbalanced data
- Built-in handling of missing values
- Feature importance analysis
- Fast training with parallel processing
- Regularization to prevent overfitting

### Handling Imbalanced Data

**SMOTE (Synthetic Minority Over-sampling Technique)**
- Generates synthetic fraud samples
- Balances training data to 50% fraud representation
- Prevents model bias toward majority class
- Applied only to training set (not validation/test)

### Threshold Optimization

**F-beta Score Optimization (β=2)**

The model uses F-beta score to find the optimal classification threshold, allowing you to prioritize catching fraud over minimizing false alarms based on business needs.

**How It Works:**
1. Tests 90 different thresholds (0.05 to 0.95)
2. Calculates Precision, Recall, and F-beta for each threshold
3. Selects threshold with highest F-beta score
4. Beta parameter controls the recall vs precision tradeoff

**The Beta Parameter:**
- **β = 0.5**: Precision matters 2x more (avoid false alarms)
- **β = 1.0**: Equal weight (standard F1-score)
- **β = 2.0**: Recall matters 2x more (catch more fraud) ← **DEFAULT**
- **β = 3.0**: Recall matters 3x more (maximum fraud detection)

**Customizing for Your Business:**

You should adjust beta based on your specific cost structure:

## 📈 Visualizations

The model generates four sets of plots:

### 1. **Initial Performance (Threshold = 0.5)**
- Confusion matrix
- ROC curve
- Precision-Recall curve

### 2. **Threshold Analysis**
- Metrics vs Threshold (Recall, Precision, F2-Score)
- Errors vs Threshold (False Negatives, False Positives)

### 3. **Optimized Performance (Threshold = 0.15)**
- Updated confusion matrix
- Updated ROC curve
- Updated Precision-Recall curve

### 4. **Test Set Performance**
- Final evaluation on holdout data

### Key Metrics Explained

- **Recall (Sensitivity)**: Of all actual frauds, how many did we catch?
  - *Critical for fraud detection*
  - Our model: 85.71% (with β=2.0)
  - Formula: `TP / (TP + FN)`

- **Precision**: Of all predicted frauds, how many were actually fraud?
  - *Affects customer experience (false alarms)*
  - Our model: 87.50% (with β=2.0)
  - Formula: `TP / (TP + FP)`

- **F2-Score**: Balanced metric favoring recall (2x weight)
  - *Optimizes business objectives*
  - Our model: 0.8607
  - Formula: `5 × (P × R) / (4 × P + R)`

```

## 👥 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or feedback, please open an issue in the repository.

**Note**: This model is for educational purposes. For production deployment, additional security measures, monitoring, and compliance checks are required.