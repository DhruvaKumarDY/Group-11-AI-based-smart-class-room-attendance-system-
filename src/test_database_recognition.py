import cv2
import numpy as np
import os
from collections import defaultdict

# ============================================================
# PATHS
# ============================================================

DETECTOR_MODEL = "models/face_detection_yunet_2026may.onnx"
RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"
DATABASE_FILE = "embeddings/student_embeddings.npz"

# Same threshold used in our earlier tests
THRESHOLD = 0.363

# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(DETECTOR_MODEL):
    print("❌ YuNet model not found")
    exit()

if not os.path.exists(RECOGNITION_MODEL):
    print("❌ SFace model not found")
    exit()

if not os.path.exists(DATABASE_FILE):
    print("❌ Embedding database not found")
    exit()

print("✅ All required files found")
print()

# ============================================================
# LOAD DATABASE
# ============================================================

data = np.load(DATABASE_FILE, allow_pickle=True)

embeddings = data["embeddings"]
students = data["students"]
image_paths = data["image_paths"]

print("Database loaded")
print("Embeddings:", embeddings.shape)
print("Students:", len(set(students)))
print()

# ============================================================
# LOAD YUNET
# ============================================================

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
print()

# ============================================================
# LOAD SFACE
# ============================================================

print("Loading SFace...")

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNITION_MODEL,
    ""
)

print("✅ SFace loaded")
print()

# ============================================================
# FUNCTION: GENERATE EMBEDDING
# ============================================================

def get_embedding(image_path):

    image = cv2.imread(image_path)

    if image is None:
        return None

    height, width = image.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    if faces is None or len(faces) == 0:
        return None

    # Choose largest face
    largest_face = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    try:
        aligned_face = recognizer.alignCrop(
            image,
            largest_face
        )

        feature = recognizer.feature(
            aligned_face
        )

        return feature.flatten().astype(np.float32)

    except Exception:
        return None


# ============================================================
# VALIDATION
# ============================================================

print("==========================================")
print("       AUTOMATIC RECOGNITION VALIDATION")
print("==========================================")
print()

total = 0
correct = 0
failed = 0

student_results = defaultdict(lambda: [0, 0])

wrong_predictions = []

# ============================================================
# TEST EVERY IMAGE
# ============================================================

for current_index in range(len(image_paths)):

    test_path = str(image_paths[current_index])
    actual_student = str(students[current_index])

    total += 1

    print(
        f"[{total}/{len(image_paths)}] "
        f"Testing {actual_student}..."
    )

    # Generate test embedding
    test_embedding = get_embedding(test_path)

    if test_embedding is None:
        print("   ❌ Face detection/embedding failed")
        failed += 1
        continue

    # --------------------------------------------------------
    # Compare against every OTHER image
    # --------------------------------------------------------

    best_similarity = -1
    best_student = None
    best_reference = None

    for database_index in range(len(embeddings)):

        # IMPORTANT:
        # Do not compare image with itself
        if database_index == current_index:
            continue

        reference_embedding = embeddings[database_index]

        similarity = cv2.norm(
            test_embedding,
            reference_embedding,
            cv2.NORM_L2
        )

        # Convert L2 distance into similarity score
        cosine_similarity = float(
            np.dot(test_embedding, reference_embedding)
            /
            (
                np.linalg.norm(test_embedding)
                *
                np.linalg.norm(reference_embedding)
                + 1e-10
            )
        )

        if cosine_similarity > best_similarity:

            best_similarity = cosine_similarity
            best_student = str(students[database_index])
            best_reference = str(image_paths[database_index])

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    if best_similarity >= THRESHOLD:

        if best_student == actual_student:

            correct += 1
            student_results[actual_student][0] += 1

            print(
                f"   ✅ CORRECT"
                f" | predicted={best_student}"
                f" | similarity={best_similarity:.4f}"
            )

        else:

            student_results[actual_student][1] += 1

            print(
                f"   ❌ WRONG"
                f" | actual={actual_student}"
                f" | predicted={best_student}"
                f" | similarity={best_similarity:.4f}"
            )

            wrong_predictions.append(
                (
                    test_path,
                    actual_student,
                    best_student,
                    best_similarity,
                    best_reference
                )
            )

    else:

        student_results[actual_student][1] += 1

        print(
            f"   ⚠️ UNKNOWN"
            f" | actual={actual_student}"
            f" | similarity={best_similarity:.4f}"
        )

        wrong_predictions.append(
            (
                test_path,
                actual_student,
                "UNKNOWN",
                best_similarity,
                best_reference
            )
        )

# ============================================================
# FINAL RESULTS
# ============================================================

successful_tests = total - failed

print()
print("==========================================")
print("           FINAL VALIDATION")
print("==========================================")
print()

print(f"Total images:        {total}")
print(f"Successful tests:    {successful_tests}")
print(f"Failed tests:        {failed}")
print(f"Correct predictions: {correct}")

if successful_tests > 0:

    accuracy = (correct / successful_tests) * 100

    print(f"Accuracy:            {accuracy:.2f}%")

print()

# ============================================================
# STUDENT-WISE RESULTS
# ============================================================

print("==========================================")
print("       STUDENT-WISE RESULTS")
print("==========================================")
print()

for student in sorted(student_results.keys()):

    correct_student = student_results[student][0]
    wrong_student = student_results[student][1]

    total_student = correct_student + wrong_student

    if total_student > 0:
        student_accuracy = (
            correct_student / total_student
        ) * 100
    else:
        student_accuracy = 0

    print(
        f"{student:<25}"
        f"{correct_student}/{total_student}"
        f"  ({student_accuracy:.2f}%)"
    )

# ============================================================
# WRONG PREDICTIONS
# ============================================================

print()

print("==========================================")
print("         WRONG / UNKNOWN CASES")
print("==========================================")
print()

if len(wrong_predictions) == 0:

    print("🎉 No wrong predictions!")

else:

    for item in wrong_predictions:

        test_path = item[0]
        actual = item[1]
        predicted = item[2]
        similarity = item[3]
        reference = item[4]

        print("Test image:", test_path)
        print("Actual:", actual)
        print("Predicted:", predicted)
        print(f"Similarity: {similarity:.4f}")
        print("Reference:", reference)
        print("------------------------------------------")

print()
print("==========================================")
print("             VALIDATION DONE")
print("==========================================")
