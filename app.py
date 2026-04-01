from flask import Flask, request, jsonify
import tensorflow as tf
import cv2
import numpy as np
import mediapipe as mp
import os
import pickle

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model("projectmodel1.h5")

# Load encoder
with open("encoder.pkl1", "rb") as f:
    encoder = pickle.load(f)

# Mediapipe hands setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

FRAMES = 30
FEATURES = 126
THRESHOLD = 0.3

@app.route('/predict_video', methods=['POST'])
def predict_video():
    if 'video' not in request.files:
        return "No video file", 400

    video_file = request.files['video']
    video_path = "temp_video.mp4"
    video_file.save(video_path)

    cap = cv2.VideoCapture(video_path)
    sequence = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        row = []
        right_hand = None
        left_hand = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for i, hand_handedness in enumerate(results.multi_handedness):
                hand_label = hand_handedness.classification[0].label
                if hand_label == "Right":
                    right_hand = results.multi_hand_landmarks[i]
                elif hand_label == "Left":
                    left_hand = results.multi_hand_landmarks[i]

        # Right hand
        if right_hand:
            for lm in right_hand.landmark:
                row.extend([lm.x, lm.y, lm.z])
        else:
            row.extend([0]*63)
        # Left hand
        if left_hand:
            for lm in left_hand.landmark:
                row.extend([lm.x, lm.y, lm.z])
        else:
            row.extend([0]*63)

        if len(row) == FEATURES:
            sequence.append(row)

        if len(sequence) >= FRAMES:
            break

    cap.release()
    os.remove(video_path)

    # Fill missing frames with zeros
    while len(sequence) < FRAMES:
        sequence.append([0]*FEATURES)

    sequence = np.array([sequence], dtype=np.float32)
    prediction = model.predict(sequence)[0]

    max_confidence = np.max(prediction)
    predicted_index = np.argmax(prediction)

    if max_confidence < THRESHOLD:
        predicted_word = "غير معرف"
    else:
        predicted_word = encoder.inverse_transform([predicted_index])[0]

    return jsonify({
        "prediction": predicted_word,
        "confidence": float(max_confidence)
    })

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)