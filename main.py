import cv2
import mediapipe as mp
from scipy.spatial import distance
import winsound
from datetime import datetime

# Eye Landmarks
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Settings
EAR_THRESHOLD = 0.18
CLOSED_FRAMES = 35

counter = 0


# Eye Aspect Ratio Function
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)
    return ear


# Initialize Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Start Webcam
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            h, w, _ = frame.shape

            left_eye = []
            right_eye = []

            # Left Eye
            for idx in LEFT_EYE:

                landmark = face_landmarks.landmark[idx]

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                left_eye.append((x, y))

                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Right Eye
            for idx in RIGHT_EYE:

                landmark = face_landmarks.landmark[idx]

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                right_eye.append((x, y))

                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # EAR
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)

            ear = (left_ear + right_ear) / 2

            # Drowsiness Detection
            if ear < EAR_THRESHOLD:
                counter += 1
            else:
                counter = 0

            # Status
            status = "AWAKE"
            status_color = (0, 255, 0)

            if counter >= CLOSED_FRAMES:

                status = "DROWSY"
                status_color = (0, 0, 255)

                cv2.putText(
                    frame,
                    "DROWSINESS ALERT!",
                    (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                winsound.Beep(2500, 300)


            # ================= Dashboard =================
            cv2.rectangle(frame, (0, 0), (640, 170), (40, 40, 40), -1)
            cv2.rectangle(frame, (0, 0), (640, 170), (0, 255, 255), 2)

            cv2.putText(
                frame,
                "DRIVER DROWSINESS DETECTION SYSTEM",
                (40, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            now = datetime.now()
            date = now.strftime("%d-%m-%Y")
            time = now.strftime("%I:%M:%S %p")

            cv2.putText(frame, f"Date : {date}", (20, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            cv2.putText(frame, f"Time : {time}", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            cv2.putText(frame, f"EAR : {ear:.2f}", (20,115),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            cv2.putText(frame, f"Status : {status}", (20,140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            cv2.putText(frame, f"Closed Frames : {counter}", (20,165),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            if counter >= CLOSED_FRAMES:
                cv2.putText(
                    frame,
                    "DROWSINESS ALERT!",
                    (20,210),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    3
                )

    cv2.imshow("Driver Drowsiness Detection", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
