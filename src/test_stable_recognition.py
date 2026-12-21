import cv2
import numpy as np
from collections import deque, Counter

# ============================================================
# PATHS
# ============================================================

DETECTOR_MODEL = "models/face_detection_yunet_2026may.onnx"
RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"
EMBEDDING_DATABASE = "embeddings/student_embeddings.npz"

# ============================================================
# SETTINGS
# ============================================================

THRESHOLD = 0.363

# Number of recent recognition results to remember
HISTORY_SIZE = 7

# Minimum number of matching results required
# Example: same person must appear in at least 5 of last 7 frames
MIN_VOTES = 5

# ============================================================
# LOAD EMBEDDING DATABASE
# ============================================================

print("=" * 60)
print("STABLE LIVE FACE RECOGNITION")
print("=" * 60)

data = np.load(
    EMBEDDING_DATABASE,
    allow_pickle=True
)

stored_embeddings = data["embeddings"]
stored_labels = data["labels"]

print(f"Embeddings loaded : {stored_embeddings.shape}")
print(f"Students found    : {len(np.unique(stored_labels))}")
print(f"Threshold         : {THRESHOLD}")
print(f"Frame history     : {HISTORY_SIZE}")
print(f"Required votes    : {MIN_VOTES}")

# ============================================================
# LOAD YUNET
# ============================================================

print("\nLoading YuNet...")

detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL,
    "",
    (320, 320),
    0.6,
    0.3,
    5000
)

print("YuNet loaded successfully.")

# ============================================================
# LOAD SFACE
# ============================================================

print("Loading SFace...")

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNITION_MODEL,
    ""
)

print("SFace loaded successfully.")

# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("\nERROR: Could not open camera.")
    exit()

print("\nCamera opened successfully.")
print("Look at the camera.")
print("Press Q to quit.")
print("=" * 60)

# ============================================================
# RECOGNITION HISTORY
# ============================================================

recognition_history = deque(maxlen=HISTORY_SIZE)

# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = camera.read()

    if not ret:
        print("Could not read camera frame.")
        break

    # --------------------------------------------------------
    # Resize for YuNet
    # --------------------------------------------------------

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    # --------------------------------------------------------
    # FACE DETECTION
    # --------------------------------------------------------

    _, faces = detector.detect(frame)

    current_name = "UNKNOWN"
    current_similarity = 0.0

    if faces is not None and len(faces) > 0:

        # ----------------------------------------------------
        # Select largest detected face
        # ----------------------------------------------------

        largest_face = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        x, y, w, h = largest_face[:4].astype(int)

        # ----------------------------------------------------
        # ALIGN FACE
        # ----------------------------------------------------

        aligned_face = recognizer.alignCrop(
            frame,
            largest_face
        )

        # ----------------------------------------------------
        # CREATE SFACE FEATURE
        # ----------------------------------------------------

        live_feature = recognizer.feature(
            aligned_face
        )

        # ----------------------------------------------------
        # COMPARE WITH ALL STORED EMBEDDINGS
        # ----------------------------------------------------

        best_similarity = -1.0
        best_index = -1

        for i, stored_feature in enumerate(stored_embeddings):

            similarity = recognizer.match(
                live_feature,
                stored_feature,
                cv2.FaceRecognizerSF_FR_COSINE
            )

            if similarity > best_similarity:
                best_similarity = similarity
                best_index = i

        # ----------------------------------------------------
        # CHECK THRESHOLD
        # ----------------------------------------------------

        if best_similarity >= THRESHOLD:

            candidate_name = str(
                stored_labels[best_index]
            )

            current_similarity = best_similarity

            recognition_history.append(candidate_name)

            # Count recent predictions
            counts = Counter(recognition_history)

            most_common_name, vote_count = counts.most_common(1)[0]

            # ------------------------------------------------
            # STABLE RECOGNITION
            # ------------------------------------------------

            if vote_count >= MIN_VOTES:

                current_name = most_common_name

            else:

                current_name = "CHECKING"

        else:

            current_name = "UNKNOWN"
            current_similarity = best_similarity

            recognition_history.clear()

        # ----------------------------------------------------
        # DRAW FACE BOX
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # DISPLAY RESULT
        # ----------------------------------------------------

        if current_name == "CHECKING":

            display_text = (
                f"Checking... "
                f"{current_similarity:.3f}"
            )

        elif current_name == "UNKNOWN":

            display_text = (
                f"UNKNOWN "
                f"{current_similarity:.3f}"
            )

        else:

            display_text = (
                f"{current_name} "
                f"{current_similarity:.3f}"
            )

        cv2.putText(
            frame,
            display_text,
            (x, max(y - 10, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # ----------------------------------------------------
        # SHOW VOTE STATUS
        # ----------------------------------------------------

        if len(recognition_history) > 0:

            counts = Counter(recognition_history)

            if current_name != "UNKNOWN":

                candidate = counts.most_common(1)[0]

                vote_text = (
                    f"Stable votes: "
                    f"{candidate[1]}/{HISTORY_SIZE}"
                )

                cv2.putText(
                    frame,
                    vote_text,
                    (x, y + h + 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

    else:

        # No face detected
        recognition_history.clear()

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # ========================================================
    # DISPLAY CAMERA
    # ========================================================

    cv2.imshow(
        "Stable Face Recognition - Press Q to Quit",
        frame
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

camera.release()
cv2.destroyAllWindows()

print("\nCamera closed.")
print("Stable recognition test finished.")
