from flask import Flask, render_template, request
import face_recognition
import os
import numpy as np

app = Flask(__name__)

KNOWN_DIR = "known_faces"

# Load known faces at start
known_encodings = []
known_names = []

for file in os.listdir(KNOWN_DIR):
    if file.lower().endswith((".jpg", ".png")):
        image = face_recognition.load_image_file(os.path.join(KNOWN_DIR, file))
        encodings = face_recognition.face_encodings(image)
        if encodings:
            known_encodings.append(encodings[0])
            known_names.append(os.path.splitext(file)[0])

print("Known faces loaded:", known_names)

# Home page
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

# Upload route
@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return render_template("index.html", result="No file uploaded")

    file = request.files["file"]
    if file.filename == "":
        return render_template("index.html", result="No file selected")

    filepath = os.path.join("static", file.filename)
    file.save(filepath)

    # Load uploaded image
    image = face_recognition.load_image_file(filepath)
    test_encodings = face_recognition.face_encodings(image)

    if not test_encodings:
        return render_template("index.html", result="No face detected in uploaded image")

    results = []
    for test_encoding in test_encodings:
        distances = face_recognition.face_distance(known_encodings, test_encoding)
        best_match_index = np.argmin(distances)
        distance = distances[best_match_index]
        if distance < 0.65:
            confidence = (1 - distance) * 100
            name = known_names[best_match_index]
            results.append(f"{name} (Confidence: {confidence:.2f}%)")
        else:
            results.append("Unknown")

    return render_template("index.html", result=", ".join(results))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

