import cv2
from deepface import DeepFace

# Load Haarcascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Start webcam
video = cv2.VideoCapture(0)
frame_count = 0
emotions_output = {}  # To store latest emotions

while video.isOpened():
    ret, frame = video.read()
    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        # Draw red rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # Crop the face region only
        face_img = frame[y:y + h, x:x + w]

        # Analyze every 20 frames
        if frame_count % 20 == 0:
            try:
                result = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)
                emotions = result[0]['emotion']
                dominant = result[0]['dominant_emotion']
                emotions_output = emotions  # Save current emotions

                # Print in terminal
                print("----- Emotion Percentages -----")
                for emotion, score in emotions.items():
                    print(f"{emotion}: {score:.2f}%")
                print(f"Dominant Emotion: {dominant}")
                print("-------------------------------")

                # Show dominant emotion above face
                cv2.putText(frame, dominant, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            except Exception as e:
                print("DeepFace error:", e)

    # Show emotion percentages on screen (always show last known)
    y_offset = 30
    for emotion, score in emotions_output.items():
        text = f"{emotion}: {int(score)}%"
        cv2.putText(frame, text, (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_offset += 25

    frame_count += 1

    # Show webcam window
    cv2.imshow("Emotion Detection", frame)

    # Press 'q' or 'o' to stop
    key = cv2.waitKey(1)
    if key == ord('q') or key == ord('o'):
        print("Stopped by user.")
        break

# Clean up
video.release()
cv2.destroyAllWindows()
