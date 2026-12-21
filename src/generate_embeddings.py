import cv2
import os
import numpy as np

# ==============================
# PATHS
# ==============================

DETECTOR_MODEL = "models/face_detection_yunet_2026may.onnx"
RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"

DATASET_DIR = "dataset"
OUTPUT_DIR = "embeddings"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "student_embeddings.npz"
)


# ==============================
# CHECK FILES
# ==============================

if not os.path.exists(DETECTOR_MODEL):
    print("❌ YuNet model not found")
    exit()

if not os.path.exists(RECOGNITION_MODEL):
    print("❌ SFace model not found")
    exit()

if not os.path.exists(DATASET_DIR):
    print("❌ Dataset folder not found")
    exit()


# ==============================
# CREATE OUTPUT FOLDER
# ==============================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================
# LOAD MODELS
# ==============================

print("Loading YuNet...")

detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL,
    "",
    (320, 320),
    0.6,
    0.3,
    5000
)

print("✅ YuNet loaded")

print("Loading SFace...")

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNITION_MODEL,
    ""
)

print("✅ SFace loaded")


# ==============================
# FUNCTION: GET FACE
# ==============================

def get_face(image):

    height, width = image.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    if faces is None:
        return None

    if len(faces) == 0:
        return None

    # Select the largest detected face
    largest_face = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    return largest_face


# ==============================
# STORAGE
# ==============================

embeddings = []
labels = []
image_paths = []

total_images = 0
successful_images = 0
failed_images = 0


# ==============================
# PROCESS STUDENT FOLDERS
# ==============================

student_folders = sorted(
    os.listdir(DATASET_DIR)
)

for student_folder in student_folders:

    student_path = os.path.join(
        DATASET_DIR,
        student_folder
    )

    # Ignore files
    if not os.path.isdir(student_path):
        continue

    print()
    print("--------------------------------")
    print("Student:", student_folder)
    print("--------------------------------")

    image_files = sorted(
        os.listdir(student_path)
    )

    for image_file in image_files:

        image_path = os.path.join(
            student_path,
            image_file
        )

        # Only process image files
        if not image_file.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            continue

        total_images += 1

        print("Processing:", image_file)

        # Load image
        image = cv2.imread(image_path)

        if image is None:
            print("  ❌ Could not read image")
            failed_images += 1
            continue

        # ==============================
        # FACE DETECTION
        # ==============================

        face = get_face(image)

        if face is None:
            print("  ❌ No face detected")
            failed_images += 1
            continue

        # ==============================
        # FACE ALIGNMENT
        # ==============================

        try:

            aligned_face = recognizer.alignCrop(
                image,
                face
            )

        except Exception as e:

            print("  ❌ Face alignment failed")
            print("     ", e)

            failed_images += 1
            continue

        # ==============================
        # GENERATE EMBEDDING
        # ==============================

        try:

            feature = recognizer.feature(
                aligned_face
            )

        except Exception as e:

            print("  ❌ Embedding generation failed")
            print("     ", e)

            failed_images += 1
            continue

        # ==============================
        # STORE EMBEDDING
        # ==============================

        embeddings.append(
            feature.flatten().astype(np.float32)
        )

        labels.append(
            student_folder
        )

        image_paths.append(
            image_path
        )

        successful_images += 1

        print("  ✅ Embedding generated")


# ==============================
# CHECK RESULT
# ==============================

if len(embeddings) == 0:

    print()
    print("❌ No embeddings were generated.")
    exit()


# ==============================
# CONVERT TO NUMPY ARRAYS
# ==============================

embeddings_array = np.array(
    embeddings,
    dtype=np.float32
)

labels_array = np.array(
    labels
)

image_paths_array = np.array(
    image_paths
)


# ==============================
# SAVE DATABASE
# ==============================

np.savez(
    OUTPUT_FILE,
    embeddings=embeddings_array,
    labels=labels_array,
    image_paths=image_paths_array
)


# ==============================
# FINAL RESULT
# ==============================

print()
print("======================================")
print("       EMBEDDING DATABASE CREATED")
print("======================================")

print("Total images:", total_images)
print("Successful:", successful_images)
print("Failed:", failed_images)

print(
    "Embedding database shape:",
    embeddings_array.shape
)

print(
    "Students found:",
    len(set(labels))
)

print()
print("Database saved to:")
print(OUTPUT_FILE)

print("======================================")
