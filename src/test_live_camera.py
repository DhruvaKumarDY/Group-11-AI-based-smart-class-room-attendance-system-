import cv2
import numpy as np
import os
from collections import defaultdict

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DETECTOR_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "face_detection_yunet_2026may.onnx"
)

RECOGNITION_MODEL = os.path.join(
    BASE_DIR,
    "models",
    "face_recognition_sface_2021dec.onnx"
)

DATABASE = os.path.join(
    BASE_DIR,
    "embeddings",
    "student_embeddings.npz"
)

# ============================================================
# SETTINGS
# ============================================================

DETECTOR_THRESHOLD = 0.6

# Provisional threshold.
# We will calibrate this later.
RECOGNITION_THRESHOLD = 0.363

CAMERA_INDEX = 0

# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(DETECTOR_MODEL):
    print("❌ YuNet model not found")
    exit()

if not os.path.exists(RECOGNITION_MODEL):
    print("❌ SFace model not found")
    exit()

if not os.path.exists(DATABASE):
    print("❌ Embedding database not found")
    exit()

print("✅ All required files found")

# ============================================================
# LOAD DATABASE
# ============================================================

data = np.load(DATABASE)

embeddings = data["embeddings"]
labels = data["labels"]
image_paths = data["image_paths"]

print("\nDatabase loaded")
print("Embeddings:", embeddings.shape)
print("Images:", len(labels))

# Make sure embeddings are float32
embeddings = embeddings.astype(np.float32)

# ============================================================
# LOAD YUNET
# ============================================================

print("\nLoading YuNet...")

detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL,
    "",
    (320, 320),
    DETECTOR_THRESHOLD,
    0.3,
    5000
)

print("✅ YuNet loaded")

# ============================================================
# LOAD SFACE
# ============================================================

print("Loading SFace...")

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNITION_MODEL,
    ""
)

print("✅ SFace loaded")

# ============================================================
# GROUP DATABASE BY STUDENT
# ============================================================

student_indices = defaultdict(list)

for i, label in enumerate(labels):
    student_indices[str(label)].append(i)

print("\nStudents in database:")

for student, indices in student_indices.items():
    print(f"  {student}: {len(indices)} images")

# ============================================================
# OPEN CAMERA
# ============================================================

print("\nOpening MacBook camera...")

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("❌ Could not open camera")
    exit()

print("✅ Camera opened")

print("\n==========================================")
print(" LIVE RECOGNITION DEBUGGER")
print("==========================================")
print("Press Q to quit")
print("")

# ============================================================
# CAMERA LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("❌ Could not read camera frame")
        break

    # --------------------------------------------------------
    # YuNet needs input size
    # --------------------------------------------------------

    h, w = frame.shape[:2]

    detector.setInputSize((w, h))

    # --------------------------------------------------------
    # Detect faces
    # --------------------------------------------------------

    _, faces = detector.detect(frame)

    display_frame = frame.copy()

    if faces is not None:

        for face in faces:

            # ------------------------------------------------
            # Draw detection rectangle
            # ------------------------------------------------

            x, y, fw, fh = face[:4].astype(int)

            cv2.rectangle(
                display_frame,
                (x, y),
                (x + fw, y + fh),
                (0, 255, 0),
                2
            )

            # ------------------------------------------------
            # Align face
            # ------------------------------------------------

            aligned_face = recognizer.alignCrop(
                frame,
                face
            )

            # ------------------------------------------------
            # Generate SFace embedding
            # ------------------------------------------------

            feature = recognizer.feature(aligned_face)

            feature = np.asarray(
                feature,
                dtype=np.float32
            ).reshape(1, -1)

            # ------------------------------------------------
            # Compare against all reference embeddings
            # ------------------------------------------------

            results = []

            for i in range(len(embeddings)):

                similarity = recognizer.match(
                    feature,
                    embeddings[i].reshape(1, -1),
                    cv2.FaceRecognizerSF_FR_COSINE
                )

                results.append(
                    (
                        float(similarity),
                        str(labels[i]),
                        str(image_paths[i])
                    )
                )

            # ------------------------------------------------
            # Sort individual image matches
            # ------------------------------------------------

            results.sort(
                key=lambda x: x[0],
                reverse=True
            )

            # ------------------------------------------------
            # STUDENT-LEVEL SCORES
            # ------------------------------------------------

            student_scores = {}

            for student, indices in student_indices.items():

                scores = []

                for index in indices:

                    similarity = recognizer.match(
                        feature,
                        embeddings[index].reshape(1, -1),
                        cv2.FaceRecognizerSF_FR_COSINE
                    )

                    scores.append(float(similarity))

                scores.sort(reverse=True)

                # Best few images are more useful than
                # averaging every image.
                top_count = min(3, len(scores))

                top_scores = scores[:top_count]

                best_score = top_scores[0]

                average_top = sum(top_scores) / len(top_scores)

                student_scores[student] = {
                    "best": best_score,
                    "average_top": average_top,
                    "scores": scores
                }

            # ------------------------------------------------
            # SORT STUDENTS
            # ------------------------------------------------

            ranked_students = sorted(
                student_scores.items(),
                key=lambda item: item[1]["average_top"],
                reverse=True
            )

            # ------------------------------------------------
            # BEST STUDENT
            # ------------------------------------------------

            best_student = ranked_students[0][0]
            best_student_score = ranked_students[0][1]["average_top"]

            # ------------------------------------------------
            # SECOND BEST
            # ------------------------------------------------

            if len(ranked_students) > 1:

                second_student = ranked_students[1][0]

                second_score = ranked_students[1][1]["average_top"]

            else:

                second_student = "N/A"
                second_score = 0.0

            # ------------------------------------------------
            # DECISION
            # ------------------------------------------------

            if best_student_score >= RECOGNITION_THRESHOLD:

                prediction = best_student

            else:

                prediction = "UNKNOWN"

            # ------------------------------------------------
            # DISPLAY MAIN RESULT
            # ------------------------------------------------

            text_y = max(y - 15, 30)

            cv2.putText(
                display_frame,
                prediction,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2
            )

            # ------------------------------------------------
            # DISPLAY BEST SCORE
            # ------------------------------------------------

            cv2.putText(
                display_frame,
                f"Score: {best_student_score:.3f}",
                (x, y + fh + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            # ------------------------------------------------
            # DISPLAY TOP 5 STUDENTS
            # ------------------------------------------------

            panel_x = 10
            panel_y = 25

            cv2.putText(
                display_frame,
                "TOP 5 STUDENTS",
                (panel_x, panel_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            for rank, (student, info) in enumerate(
                ranked_students[:5],
                start=1
            ):

                line = (
                    f"{rank}. {student}: "
                    f"{info['average_top']:.3f} "
                    f"(best {info['best']:.3f})"
                )

                cv2.putText(
                    display_frame,
                    line,
                    (panel_x, panel_y + rank * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1
                )

            # ------------------------------------------------
            # DISPLAY MARGIN
            # ------------------------------------------------

            margin = best_student_score - second_score

            cv2.putText(
                display_frame,
                f"Margin: {margin:.3f}",
                (panel_x, panel_y + 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

    else:

        cv2.putText(
            display_frame,
            "NO FACE DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # ========================================================
    # SHOW FRAME
    # ========================================================

    cv2.imshow(
        "AI Smart Classroom - Recognition Debugger",
        display_frame
    )

    # ========================================================
    # QUIT
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("\nCamera test ended.")
