from flask import Flask, render_template, request
import numpy as np
from PIL import Image
import joblib

app = Flask(__name__)

# Load models
svm = joblib.load("models/svm.pkl")
rf = joblib.load("models/rf.pkl")
lr = joblib.load("models/lr.pkl")
kmeans = joblib.load("models/kmeans.pkl")
accuracies = joblib.load("models/accuracies.pkl")

IMG_SIZE = 24

def preprocess(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    image = np.array(image).flatten()
    return np.array([image])

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    accuracy = None

    if request.method == "POST":
        file = request.files["image"]
        model_name = request.form["model"]

        image = Image.open(file).convert("RGB")
        processed = preprocess(image)

        if model_name == "svm":
            prediction = svm.predict(processed)[0]
        elif model_name == "rf":
            prediction = rf.predict(processed)[0]
        elif model_name == "lr":
            prediction = lr.predict(processed)[0]
        elif model_name == "kmeans":
            prediction = kmeans.predict(processed)[0]

        result = "Cat 🐱" if prediction == 0 else "Dog 🐶"
        accuracy = round(accuracies[model_name] * 100, 2)

    return render_template("index.html", result=result, accuracy=accuracy)

if __name__ == "__main__":
    app.run(debug=True)
