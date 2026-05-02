# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# LOAD DATASET
data = pd.read_csv("fruit_dataset_large (1).csv")

# INDEPENDENT & DEPENDENT VARIABLES
X = data[['Weight (g)', 'Color Intensity']]  # Independent
y = data['Fruit Type']  # Dependent

# SPLIT DATA
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# MODEL
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# PREDICTIONS
y_train_pred = knn.predict(X_train)
y_val_pred = knn.predict(X_val)
y_test_pred = knn.predict(X_test)

# ACCURACY
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))
print("Validation Accuracy:", accuracy_score(y_val, y_val_pred))
print("Testing Accuracy:", accuracy_score(y_test, y_test_pred))

# DECISION BOUNDARY
h = 1
x_min, x_max = X.iloc[:, 0].min() - 10, X.iloc[:, 0].max() + 10
y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1

xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(x.shape)
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y)

plt.xlabel("Weight (g)")
plt.ylabel("Color Intensity")
plt.title("KNN Decision Boundary")

plt.show()