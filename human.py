import cv2
from deepface import DeepFace

# Load Haar cascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Start video capture
video = cv2.VideoCapture(0)

frame_count = 0

while video.isOpened():
    ret, frame = video.read()
    if not ret:
        break

    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Crop only the face region for analysis
        face_roi = frame[y:y+h, x:x+w]

        if frame_count % 20 == 0:  # analyze every 20 frames
            try:
                analyze = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                emotion = analyze[0]['dominant_emotion']

                # Display emotion text above face
                cv2.putText(frame, emotion, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            except Exception as e:
                print("Error:", e)

    frame_count += 1
    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
