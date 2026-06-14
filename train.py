from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import joblib

# Load dataset and split
data = fetch_olivetti_faces()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=42)

# Train and save the model
clf = DecisionTreeClassifier()
clf.fit(X_train, y_train)
joblib.dump(clf, 'savedmodel.pth')
print("Model trained and saved as savedmodel.pth")
