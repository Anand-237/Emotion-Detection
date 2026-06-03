import numpy as np
import argparse
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
import os

def create_model():
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48,48,1)))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(1024, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(7, activation='softmax'))
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Path to input image")
    args = ap.parse_args()

    src_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(src_dir, "model.h5")
    cascade_path = os.path.join(src_dir, "haarcascade_frontalface_default.xml")

    if not os.path.exists(model_path):
        print(f"Error: Model weights not found at {model_path}")
        return

    if not os.path.exists(cascade_path):
        print(f"Error: Haar cascade XML not found at {cascade_path}")
        return

    # Load model
    model = create_model()
    model.load_weights(model_path)
    print("Model loaded successfully.")

    # Load image
    image_path = args.image
    if not os.path.exists(image_path):
        print(f"Error: Input image not found at {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Failed to read image from {image_path}")
        return

    # Haar cascade face detection
    facecasc = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facecasc.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    emotion_dict = {0: "Angry", 1: "Disgusted", 2: "Fearful", 3: "Happy", 4: "Neutral", 5: "Sad", 6: "Surprised"}

    print(f"Detected {len(faces)} faces.")
    for i, (x, y, w, h) in enumerate(faces):
        # Draw box and prediction text (ensure coordinates are within boundaries if drawing offsets)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y + h, x:x + w]
        cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
        prediction = model.predict(cropped_img)
        maxindex = int(np.argmax(prediction))
        emotion = emotion_dict[maxindex]
        print(f"Face {i+1}: Location=({x}, {y}, {w}, {h}), Predicted Emotion={emotion} (confidence={prediction[0][maxindex]:.4f})")
        cv2.putText(frame, emotion, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Save output
    base, ext = os.path.splitext(image_path)
    output_path = f"{base}_output{ext}"
    cv2.imwrite(output_path, frame)
    print(f"Output saved to {output_path}")

if __name__ == "__main__":
    main()
