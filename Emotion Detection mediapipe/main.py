
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import mediapipe as mp
import time

# =========================
# IMPORT MODEL
# =========================

from model import ResNet50_CBAM

# =========================
# DEVICE
# =========================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using Device:", device)

# =========================
# LOAD MODEL
# =========================

model = ResNet50_CBAM(num_classes=8)

state_dict = torch.load("model.pth", map_location=device)

# remove DataParallel prefix
new_state_dict = {}

for k, v in state_dict.items():

    name = k.replace("module.", "")

    new_state_dict[name] = v

model.load_state_dict(new_state_dict)

model.to(device)

model.eval()

print("Model Loaded Successfully")

# =========================
# CLASS NAMES
# =========================

classes = [
    "Neutral",
    "Happy",
    "Sad",
    "Surprise",
    "Fear",
    "Disgust",
    "Anger",
    "Contempt"
]

# =========================
# IMAGE TRANSFORMS
# =========================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# MEDIAPIPE FACE DETECTOR
# =========================

mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.6
)

# =========================
# START CAMERA
# =========================

# 0 = laptop webcam
# 1 or 2 = phone camera (DroidCam/IP Webcam)

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev_time = 0

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame")
        break

    # mirror effect
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    # =========================
    # BGR -> RGB
    # =========================

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # =========================
    # FACE DETECTION
    # =========================

    results = face_detector.process(rgb_frame)

    if results.detections:

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)

            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            x2 = x1 + bw
            y2 = y1 + bh

            # =========================
            # PADDING
            # =========================

            padding = 25

            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)

            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)

            # =========================
            # CROP FACE
            # =========================

            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            # =========================
            # PREPROCESS
            # =========================

            face_rgb = cv2.cvtColor(
                face,
                cv2.COLOR_BGR2RGB
            )

            face_pil = Image.fromarray(face_rgb)

            input_tensor = transform(face_pil)

            input_tensor = input_tensor.unsqueeze(0)

            input_tensor = input_tensor.to(device)

            # =========================
            # PREDICTION
            # =========================

            with torch.no_grad():

                outputs = model(input_tensor)

                probs = F.softmax(outputs, dim=1)

                confidence, pred = torch.max(
                    probs,
                    dim=1
                )

                confidence = confidence.item() * 100

                emotion = classes[pred.item()]

            # =========================
            # CONFIDENCE FILTER
            # =========================

            if confidence < 40:
                continue

            # =========================
            # LABEL
            # =========================

            label = f"{emotion}: {confidence:.1f}%"

            # =========================
            # DRAW BOX
            # =========================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # =========================
            # LABEL BACKGROUND
            # =========================

            cv2.rectangle(
                frame,
                (x1, y1 - 35),
                (x2, y1),
                (0, 255, 0),
                -1
            )

            # =========================
            # LABEL TEXT
            # =========================

            cv2.putText(
                frame,
                label,
                (x1 + 10, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2
            )

    # =========================
    # FPS COUNTER
    # =========================

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # =========================
    # SHOW WINDOW
    # =========================

    cv2.imshow(
        "Real-Time Emotion Detection",
        frame
    )

    # =========================
    # QUIT
    # =========================

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================

cap.release()

cv2.destroyAllWindows()

