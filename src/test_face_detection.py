import cv2
import os

MODEL_PATH = "models/face_detection_yunet_2026may.onnx"

IMAGE_PATH = (
    "dataset/02_Dhanush/"
    "WhatsApp Image 2026-09-02 at 19.42.37 (1).jpeg"
)

# Check model
if not os.path.exists(MODEL_PATH):
    print("❌ YuNet model not found!")
    exit()

# Check image
if not os.path.exists(IMAGE_PATH):
    print("❌ Image not found!")
    print(IMAGE_PATH)
    exit()

print("✅ Model found")
print("✅ Image found")

# Load image
image = cv2.imread(IMAGE_PATH)

if image is None:
    print("❌ Could not read image")
    exit()

height, width = image.shape[:2]

print("Image size:", width, "x", height)

# Create YuNet detector
detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (320, 320),
    0.9,
    0.3,
    5000
)

detector.setInputSize((width, height))

print("✅ YuNet loaded")

# Detect faces
_, faces = detector.detect(image)

if faces is None:
    print("❌ No face detected")
else:
    print("✅ Faces detected:", len(faces))

    for i, face in enumerate(faces):

        x, y, w, h = face[:4].astype(int)

        print(
            f"Face {i + 1}: "
            f"x={x}, y={y}, width={w}, height={h}"
        )

        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image,
            "Face",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

# Display result
cv2.imshow("YuNet Face Detection", image)

print("Press any key in the image window to close.")

cv2.waitKey(0)
cv2.destroyAllWindows()
