import cv2
from deepface import DeepFace

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Start video capture
video = cv2.VideoCapture(0)

frame_count = 0

while video.isOpened():
    ret, frame = video.read()
    if not ret:
        break

    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5)

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        # Draw rectangle around each face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Crop only the face region
        face_roi = frame[y:y+h, x:x+w]

        if frame_count % 20 == 0:  # analyze every 20 frames
            try:
                analyze = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)

                # Handle both dict and list outputs
                if isinstance(analyze, list):
                    emotion = analyze[0]['dominant_emotion']
                else:
                    emotion = analyze['dominant_emotion']

                # Print result in terminal
                print(f"Person {idx}: {emotion}")

                # Also show on video (optional)
                cv2.putText(frame, f"Person {idx}: {emotion}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            except Exception as e:
                print("Error:", e)

    frame_count += 1
    cv2.imshow("Multi-Person Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
