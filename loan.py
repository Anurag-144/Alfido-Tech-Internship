from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             roc_curve, auc, precision_recall_curve)
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================
print("="*80)
print("LOADING AND PREPROCESSING DATA")
print("="*80)

df = pd.read_csv('loan_prediction.csv')
print(f"Initial shape: {df.shape}")

# Remove duplicates
df = df.drop_duplicates()
print(f"Shape after removing duplicates: {df.shape}")

# Drop ID column if exists
if 'Loan_ID' in df.columns:
    df = df.drop(columns=['Loan_ID'])

# Clean specific columns
df['Dependents'] = df['Dependents'].astype(str).str.replace(
    '+', '', regex=False).replace('nan', np.nan)
df['LoanAmount'] = pd.to_numeric(df['LoanAmount'], errors='coerce')
df['CoapplicantIncome'] = pd.to_numeric(
    df['CoapplicantIncome'], errors='coerce')
df['ApplicantIncome'] = pd.to_numeric(df['ApplicantIncome'], errors='coerce')
df['Loan_Amount_Term'] = pd.to_numeric(df['Loan_Amount_Term'], errors='coerce')
df['Credit_History'] = pd.to_numeric(df['Credit_History'], errors='coerce')

# Process target variable
df['Loan_Status'] = df['Loan_Status'].astype(str).str.strip().str.upper().map({
    'Y': 1, 'YES': 1, 'N': 0, 'NO': 0})
if df['Loan_Status'].isnull().any():
    df['Loan_Status'] = df['Loan_Status'].fillna(df['Loan_Status'].mode()[0])

# Separate features and target
target = 'Loan_Status'
y = df[target].astype(int)
X = df.drop(columns=[target])

print(f"\nTarget distribution:")
print(y.value_counts(normalize=True))

# Identify feature types
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_features = X.select_dtypes(
    include=['object', 'category']).columns.tolist()

print(f"\nNumeric features ({len(numeric_features)}): {numeric_features}")
print(
    f"Categorical features ({len(categorical_features)}): {categorical_features}")

# ============================================================================
# BUILD PREPROCESSING PIPELINE
# ============================================================================
num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', num_transformer, numeric_features),
    ('cat', cat_transformer, categorical_features)
])

# ============================================================================
# TRAIN-TEST SPLIT
# ============================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")
print(f"Train target distribution:\n{y_train.value_counts(normalize=True)}")
print(f"Test target distribution:\n{y_test.value_counts(normalize=True)}")

# ============================================================================
# BUILD AND TRAIN MODELS
# ============================================================================
print("\n" + "="*80)
print("TRAINING MODELS")
print("="*80)

# Logistic Regression
clf_lr = Pipeline([
    ('pre', preprocessor),
    ('clf', LogisticRegression(max_iter=1000, random_state=42))
])

# Random Forest with class balancing
clf_rf = Pipeline([
    ('pre', preprocessor),
    ('clf', RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    ))
])

print("\nTraining Logistic Regression...")
clf_lr.fit(X_train, y_train)
print("✓ Logistic Regression trained")

print("\nTraining Random Forest...")
clf_rf.fit(X_train, y_train)
print("✓ Random Forest trained")

# ============================================================================
# CROSS-VALIDATION
# ============================================================================
print("\n" + "="*80)
print("CROSS-VALIDATION SCORES")
print("="*80)

cv_scores_lr = cross_val_score(
    clf_lr, X_train, y_train, cv=5, scoring='roc_auc')
cv_scores_rf = cross_val_score(
    clf_rf, X_train, y_train, cv=5, scoring='roc_auc')

print(
    f"\nLogistic Regression CV ROC-AUC: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std():.4f})")
print(
    f"Random Forest CV ROC-AUC: {cv_scores_rf.mean():.4f} (+/- {cv_scores_rf.std():.4f})")

# ============================================================================
# PREDICTIONS
# ============================================================================
pred_lr = clf_lr.predict(X_test)
pred_rf = clf_rf.predict(X_test)

proba_lr = clf_lr.predict_proba(X_test)[:, 1] if hasattr(
    clf_lr.named_steps['clf'], 'predict_proba') else None
proba_rf = clf_rf.predict_proba(X_test)[:, 1]

# ============================================================================
# EVALUATION METRICS
# ============================================================================


def print_metrics(name, y_true, y_pred, y_proba):
    print(f"\n{'='*80}")
    print(f"{name}")
    print('='*80)
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1 Score:  {f1_score(y_true, y_pred, zero_division=0):.4f}")
    if y_proba is not None and len(np.unique(y_true)) > 1:
        print(f"ROC-AUC:   {roc_auc_score(y_true, y_proba):.4f}")
    print(f"\n{classification_report(y_true, y_pred, zero_division=0)}")


print("\n" + "="*80)
print("MODEL PERFORMANCE ON TEST SET")
print("="*80)

print_metrics('Logistic Regression', y_test, pred_lr, proba_lr)
print_metrics('Random Forest', y_test, pred_rf, proba_rf)

# ============================================================================
# OPTIMAL THRESHOLD ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("OPTIMAL THRESHOLD ANALYSIS")
print("="*80)

precision, recall, thresholds = precision_recall_curve(y_test, proba_rf)
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
optimal_idx = np.argmax(f1_scores[:-1])  # Exclude last element
optimal_threshold = thresholds[optimal_idx]

print(f"\nRandom Forest Optimal Threshold: {optimal_threshold:.3f}")
print(f"F1 Score at optimal threshold: {f1_scores[optimal_idx]:.4f}")

# Apply optimal threshold
pred_rf_optimal = (proba_rf >= optimal_threshold).astype(int)
print(
    f"F1 Score with default threshold (0.5): {f1_score(y_test, pred_rf):.4f}")
print(
    f"F1 Score with optimal threshold: {f1_score(y_test, pred_rf_optimal):.4f}")

# ============================================================================
# FEATURE IMPORTANCE (Random Forest)
# ============================================================================
print("\n" + "="*80)
print("FEATURE IMPORTANCE (TOP 10)")
print("="*80)

# Get feature names after preprocessing
feature_names = numeric_features.copy()
if categorical_features:
    cat_feature_names = clf_rf.named_steps['pre'].named_transformers_[
        'cat'].named_steps['ohe'].get_feature_names_out(categorical_features)
    feature_names.extend(cat_feature_names)

importances = clf_rf.named_steps['clf'].feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print(f"\n{feature_importance_df.head(10).to_string(index=False)}")

# ============================================================================
# ERROR ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("ERROR ANALYSIS")
print("="*80)

errors_rf = X_test[pred_rf != y_test]
print(f"\nNumber of misclassifications (Random Forest): {len(errors_rf)}")
print(f"Error rate: {len(errors_rf) / len(y_test):.2%}")

# ============================================================================
# VISUALIZATIONS
# ============================================================================
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

# Confusion Matrices
cm_lr = confusion_matrix(y_test, pred_lr)
cm_rf = confusion_matrix(y_test, pred_rf)

plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Logistic Regression')
plt.xlabel('Predicted')
plt.ylabel('Actual')

plt.subplot(1, 3, 2)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')

# Feature Importance
plt.subplot(1, 3, 3)
top_features = feature_importance_df.head(10)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importance')
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig('confusion_matrices_and_features.png',
            dpi=300, bbox_inches='tight')
plt.show()
print("✓ Saved: confusion_matrices_and_features.png")

# ROC Curves
if len(np.unique(y_test)) > 1:
    fpr_lr, tpr_lr, _ = roc_curve(
        y_test, proba_lr) if proba_lr is not None else (None, None, None)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, proba_rf)
    roc_auc_lr = auc(fpr_lr, tpr_lr) if fpr_lr is not None else None
    roc_auc_rf = auc(fpr_rf, tpr_rf)

    plt.figure(figsize=(8, 6))
    if fpr_lr is not None:
        plt.plot(fpr_lr, tpr_lr,
                 label=f'Logistic Regression (AUC = {roc_auc_lr:.3f})', linewidth=2)
    plt.plot(fpr_rf, tpr_rf,
             label=f'Random Forest (AUC = {roc_auc_rf:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve Comparison', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3)
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Saved: roc_curves.png")

# ============================================================================
# SAVE MODELS
# ============================================================================
print("\n" + "="*80)
print("SAVING MODELS")
print("="*80)

joblib.dump(clf_rf, 'loan_model_rf.joblib')
joblib.dump(clf_lr, 'loan_model_lr.joblib')

# Save metadata
metadata = {
    'train_size': len(X_train),
    'test_size': len(X_test),
    'rf_cv_roc_auc': cv_scores_rf.mean(),
    'lr_cv_roc_auc': cv_scores_lr.mean(),
    'rf_test_roc_auc': roc_auc_score(y_test, proba_rf),
    'lr_test_roc_auc': roc_auc_score(y_test, proba_lr) if proba_lr is not None else None,
    'rf_optimal_threshold': optimal_threshold,
    'feature_names': feature_names,
    'numeric_features': numeric_features,
    'categorical_features': categorical_features
}
joblib.dump(metadata, 'model_metadata.joblib')

print("✓ Saved: loan_model_rf.joblib")
print("✓ Saved: loan_model_lr.joblib")
print("✓ Saved: model_metadata.joblib")

print("\n" + "="*80)
print("PIPELINE COMPLETE!")
print("="*80)
