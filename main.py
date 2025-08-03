import cv2
import numpy as np
import sys

print("Starting face detection program...")

# Load OpenCV's Haar Cascade for face detection
print("Loading face detection model...")
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open webcam
print("Attempting to open webcam...")
cap = cv2.VideoCapture(0)

# Check if webcam opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam. Please check if it's connected and not being used by another application.")
    sys.exit(1)

print("Webcam opened successfully!")
print("Press 'q' to exit the webcam feed.")

frame_count = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture video. Exiting...")
            break
            
        frame_count += 1
        if frame_count % 30 == 0:  # Print status every 30 frames
            print(f"Processing frame {frame_count}...")

        # Convert frame to grayscale
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the frame
        faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

        for (x, y, w, h) in faces:
            # Draw a bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, "Face Detected", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # Show the frame
        cv2.imshow('Face Detection', frame)

        # Break loop with 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User pressed 'q' to quit.")
            break

except Exception as e:
    print(f"An error occurred: {str(e)}")
finally:
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    print(f"Program ended. Processed {frame_count} frames.")
