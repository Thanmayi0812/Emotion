import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0)

print("Press Q to stop\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        result = DeepFace.analyze(
            img_path=frame,
            actions=['emotion'],
            detector_backend='retinaface',
            enforce_detection=True
        )

        emotions = result[0]['emotion']
        dominant_emotion = result[0]['dominant_emotion']
        accuracy = emotions[dominant_emotion]

        print(f"Emotion: {dominant_emotion} | Accuracy: {accuracy:.2f}%")

    except:
        print("Face not detected")

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
