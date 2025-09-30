import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import config

# Dataset ----------------------------------------------------------------------------------------------------------
spam_df = pd.read_csv("spam.csv")

print("Dataset Loaded...")
print(spam_df.info())
print(spam_df.head())

# Train/Test Split ------------------------------------------------------------------------------------------------
train_df = spam_df.iloc[:config.TRAIN_SIZE]
test_df = spam_df.iloc[config.TRAIN_SIZE:]

X_train = train_df.iloc[:, :-1]
y_train = train_df.iloc[:, -1]
X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

print(f"Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

# Decision Tree --------------------------------------------------------------------------------------------------
dt_clf = DecisionTreeClassifier(**config.DECISION_TREE_PARAMS)
dt_clf.fit(X_train, y_train)

y_pred_dt = dt_clf.predict(X_test)

print("\n--- Decision Tree Results ---")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Classification Report:\n", classification_report(y_test, y_pred_dt))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))

# Random Forest -------------------------------------------------------------------------------------------------
rf_clf = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
rf_clf.fit(X_train, y_train)

y_pred_rf = rf_clf.predict(X_test)

print("\n--- Random Forest Results ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Classification Report:\n", classification_report(y_test, y_pred_rf))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
