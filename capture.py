import cv2
from deepface import DeepFace
import os

# Create folder to save captures
if not os.path.exists("captures"):
    os.makedirs("captures")

# Open webcam
cap = cv2.VideoCapture(0)
capture_count = 0  # To number captured images

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        # Analyze emotion
        result = DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False
        )

        # Get dominant emotion
        emotion = result[0]['dominant_emotion']

        # Display emotion
        cv2.putText(
            frame,
            f"Emotion: {emotion}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    except Exception as e:
        pass

    # Show output
    cv2.imshow("Emotion Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):  # Press 'q' to quit
        break
    elif key == ord('c'):  # Press 'c' to capture current frame
        capture_count += 1
        filename = f"captures/capture_{capture_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📸 Captured image saved as {filename}")

# Release camera
cap.release()
cv2.destroyAllWindows()
