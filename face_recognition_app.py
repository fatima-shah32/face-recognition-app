import face_recognition
import os
import numpy as np

KNOWN_DIR = "known_faces"
TEST_DIR = "test_images"

known_encodings = []
known_names = []

# ----------------------------
# LOAD KNOWN FACES
# ----------------------------
for file in os.listdir(KNOWN_DIR):
    if file.lower().endswith((".jpg", ".png")):
        image_path = os.path.join(KNOWN_DIR, file)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)

        if len(encodings) == 0:
            print(f"WARNING: No face found in known image {file}")
            continue

        known_encodings.append(encodings[0])
        known_names.append(os.path.splitext(file)[0])

print("\nKnown faces loaded:", len(known_encodings))
print("Known names:", known_names)

if len(known_encodings) == 0:
    print("\nERROR: No valid known faces found.")
    print("Fix this first before testing images.")
    exit(1)

# ----------------------------
# TEST IMAGES
# ----------------------------
for test_file in os.listdir(TEST_DIR):
    if test_file.lower().endswith((".jpg", ".png")):
        test_path = os.path.join(TEST_DIR, test_file)
        test_image = face_recognition.load_image_file(test_path)
        test_encodings = face_recognition.face_encodings(test_image)

        print(f"\nResults for {test_file}:")
        print("Faces found in test image:", len(test_encodings))

        if len(test_encodings) == 0:
            print("No face detected")
            continue

        for test_encoding in test_encodings:
            distances = face_recognition.face_distance(known_encodings, test_encoding)
            best_match_index = np.argmin(distances)
            distance = distances[best_match_index]

            if distance < 0.65:
                confidence = (1 - distance) * 100
                name = known_names[best_match_index]
                print(f"Detected: {name} (Confidence: {confidence:.2f}%)")
            else:
                print("Detected: Unknown")

