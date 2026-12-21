import cv2
import os

# ==========================================
# SFace Face Recognition Test
# ==========================================

DETECTOR_MODEL = "models/face_detection_yunet_2026may.onnx"
RECOGNITION_MODEL = "models/face_recognition_sface_2021dec.onnx"

IMAGE_1 = (
    "dataset/02_Dhanush/"
    "WhatsApp Image 2026-09-02 at 19.42.37 (1).jpeg"
)

IMAGE_2 = (
    "dataset/02_Dhanush/"
    "WhatsApp Image 2026-09-02 at 19.42.38.jpeg"
)


# ------------------------------------------
# Check files
# ------------------------------------------

if not os.path.exists(DETECTOR_MODEL):
    print("❌ YuNet model not found")
    exit()

if not os.path.exists(RECOGNITION_MODEL):
    print("❌ SFace model not found")
    exit()

if not os.path.exists(IMAGE_1):
    print("❌ Image 1 not found")
    exit()

if not os.path.exists(IMAGE_2):
    print("❌ Image 2 not found")
    exit()

print("✅ All required files found")


# ------------------------------------------
# Load images
# ------------------------------------------

image1 = cv2.imread(IMAGE_1)
image2 = cv2.imread(IMAGE_2)

if image1 is None or image2 is None:
    print("❌ Could not read one of the images")
    exit()

print("✅ Images loaded")


# ------------------------------------------
# Create YuNet detector
# ------------------------------------------

detector = cv2.FaceDetectorYN.create(
    DETECTOR_MODEL,
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)


# ------------------------------------------
# Create SFace recognizer
# ------------------------------------------

recognizer = cv2.FaceRecognizerSF.create(
    RECOGNITION_MODEL,
    ""
)

print("✅ YuNet loaded")
print("✅ SFace loaded")


# ------------------------------------------
# Function to detect one face
# ------------------------------------------

def get_face(image):

    height, width = image.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(image)

    if faces is None:
        return None

    if len(faces) == 0:
        return None

    # Use the largest detected face
    largest_face = max(
        faces,
        key=lambda face: face[2] * face[3]
    )

    return largest_face


# ------------------------------------------
# Detect faces
# ------------------------------------------

face1 = get_face(image1)
face2 = get_face(image2)

if face1 is None:
    print("❌ No face detected in Image 1")
    exit()

if face2 is None:
    print("❌ No face detected in Image 2")
    exit()

print("✅ Face detected in Image 1")
print("✅ Face detected in Image 2")


# ------------------------------------------
# Align faces
# ------------------------------------------

aligned1 = recognizer.alignCrop(image1, face1)
aligned2 = recognizer.alignCrop(image2, face2)

print("✅ Faces aligned")


# ------------------------------------------
# Generate SFace embeddings
# ------------------------------------------

feature1 = recognizer.feature(aligned1)
feature2 = recognizer.feature(aligned2)

print("✅ Embedding 1 generated")
print("✅ Embedding 2 generated")

print("Embedding shape:", feature1.shape)


# ------------------------------------------
# Compare the two faces
# ------------------------------------------

similarity = recognizer.match(
    feature1,
    feature2,
    cv2.FaceRecognizerSF_FR_COSINE
)

print()
print("================================")
print("       SFACE RESULT")
print("================================")
print("Cosine similarity:", similarity)
print("================================")


# ------------------------------------------
# Simple result
# ------------------------------------------

if similarity >= 0.363:
    print("✅ SAME PERSON")
else:
    print("❌ DIFFERENT PERSON")
