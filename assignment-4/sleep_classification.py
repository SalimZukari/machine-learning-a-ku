import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV


X_train = pd.read_csv('X_train.csv', header=None)
y_train = pd.read_csv('y_train.csv', header=None)
X_test = pd.read_csv('X_test.csv', header=None)
y_test = pd.read_csv('y_test.csv', header=None)

#X_train.info()


class_cnt = y_train[0].value_counts()
class_freq = y_train[0].value_counts() / len(y_train)


for i in range(len(class_cnt)):
    print(f"Class {i}: {class_cnt[i]} samples ({class_freq[i]:.4f})")

#1.2.1 Logistic Regression
y_train_val = y_train.values.ravel()
y_test_val = y_test.values.ravel()

log_reg = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42)
log_reg.fit(X_train, y_train_val)
#print(f"Number of iterations: {log_reg.n_iter_}")


y_train_pred_lr = log_reg.predict(X_train)
y_test_pred_lr = log_reg.predict(X_test)

train_loss_lr = 1 - accuracy_score(y_train_val, y_train_pred_lr)
test_loss_lr = 1 - accuracy_score(y_test_val, y_test_pred_lr)

print("--- Logistic Regression ---")
print(f"Training Loss: {train_loss_lr:.4f}")
print(f"Test Loss: {test_loss_lr:.4f}")

# 1.2.2 Random Forest

tree_counts = [50, 100, 200]

for tree in tree_counts:
    random_forest = RandomForestClassifier(n_estimators=tree, oob_score=True, random_state=42, n_jobs=-1)
    random_forest.fit(X_train, y_train_val)

    y_train_pred_rf = random_forest.predict(X_train)
    y_test_pred_rf = random_forest.predict(X_test)

    train_loss_rf = 1 - accuracy_score(y_train_val, y_train_pred_rf)
    test_loss_rf = 1 - accuracy_score(y_test_val, y_test_pred_rf)
    oob_error = 1 - random_forest.oob_score_

    print(f"--- Random Forest with {tree} trees ---")
    print(f"Training Loss: {train_loss_rf:.4f}")
    print(f"Test Loss: {test_loss_rf:.4f}")
    print(f"OOB Error: {oob_error:.4f}")

# 1.2.3 K-Nearest Neighbors (KNN)
k_range = range(1, 201, 2)
k_val = dict(n_neighbors=k_range)


knn = KNeighborsClassifier()
grid_search = GridSearchCV(knn, k_val, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train_val)

# The best k found by cross-validation
best_k = grid_search.best_params_['n_neighbors']
print("Best parameters:", grid_search.best_params_)


best_knn_model = grid_search.best_estimator_

y_train_pred_knn = best_knn_model.predict(X_train)
y_test_pred_knn = best_knn_model.predict(X_test)

train_loss_knn = 1 - accuracy_score(y_train_val, y_train_pred_knn)
test_loss_knn = 1 - accuracy_score(y_test_val, y_test_pred_knn)

print(f"\nResults for k={best_k}:")
print(f"  Training Loss: {train_loss_knn:.4f}")
print(f"  Test Loss: {test_loss_knn:.4f}")


