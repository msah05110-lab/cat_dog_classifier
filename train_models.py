import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score
import joblib
import warnings

warnings.filterwarnings("ignore")

print("Loading dataset...")

data_dir = "dataset"
categories = ["cats", "dogs"]

X = []
y = []

IMG_SIZE = 24
LIMIT_PER_CLASS = 4000   # 4000 cats + 4000 dogs = 8000 total

for label, category in enumerate(categories):
    path = os.path.join(data_dir, category)
    count = 0

    for img in os.listdir(path):

        if count >= LIMIT_PER_CLASS:
            break

        img_path = os.path.join(path, img)

        try:
            image = Image.open(img_path).convert("RGB")
            image = image.resize((IMG_SIZE, IMG_SIZE))
            image = np.array(image).flatten()

            X.append(image)
            y.append(label)
            count += 1

        except:
            continue

print("Total Images Used:", len(X))

X = np.array(X)
y = np.array(y)

# Shuffle data
from sklearn.utils import shuffle
X, y = shuffle(X, y, random_state=42)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Models...")

# FAST Models
svm = LinearSVC(max_iter=5000)
rf = RandomForestClassifier(n_estimators=50)
lr = LogisticRegression(max_iter=1000)
kmeans = MiniBatchKMeans(n_clusters=2, random_state=42)

# Train
svm.fit(X_train, y_train)
rf.fit(X_train, y_train)
lr.fit(X_train, y_train)
kmeans.fit(X_train)

# Accuracy
svm_acc = accuracy_score(y_test, svm.predict(X_test))
rf_acc = accuracy_score(y_test, rf.predict(X_test))
lr_acc = accuracy_score(y_test, lr.predict(X_test))
kmeans_acc = accuracy_score(y_test, kmeans.predict(X_test))

print("\nTraining Complete!")
print("SVM:", round(svm_acc * 100, 2), "%")
print("Random Forest:", round(rf_acc * 100, 2), "%")
print("Logistic Regression:", round(lr_acc * 100, 2), "%")
print("KMeans:", round(kmeans_acc * 100, 2), "%")

# Save Models
os.makedirs("models", exist_ok=True)

joblib.dump(svm, "models/svm.pkl")
joblib.dump(rf, "models/rf.pkl")
joblib.dump(lr, "models/lr.pkl")
joblib.dump(kmeans, "models/kmeans.pkl")

accuracies = {
    "svm": svm_acc,
    "rf": rf_acc,
    "lr": lr_acc,
    "kmeans": kmeans_acc
}

joblib.dump(accuracies, "models/accuracies.pkl")

print("\nModels Saved Successfully!")
