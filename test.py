import joblib
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load data and the saved model
data = fetch_olivetti_faces()
_, X_test, _, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=42)
clf = joblib.load('savedmodel.pth')

# Compute and display accuracy
print(f"Test Accuracy: {clf.score(X_test, y_test):.4f}")
