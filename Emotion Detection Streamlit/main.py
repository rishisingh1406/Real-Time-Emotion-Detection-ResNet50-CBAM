import streamlit as st
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import mediapipe as mp
import numpy as np
import io

# IMPORT MODEL
from model import ResNet50_CBAM

# PAGE CONFIG
st.set_page_config(
    page_title="Emotion Detection",
    layout="wide"
)

st.title(" Emotion Detection App")
st.write("Upload an image and detect facial emotions.")

# DEVICE
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.write(f"Using Device: {device}")

# LOAD MODEL
@st.cache_resource
def load_model():
    model = ResNet50_CBAM(num_classes=8)
    state_dict = torch.load("model.pth", map_location=device)
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "")
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model

model = load_model()
st.success("Model Loaded Successfully")

# CLASS NAMES
classes = ["Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger", "Contempt"]

# IMAGE TRANSFORMS
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# MEDIAPIPE FACE DETECTOR
mp_face_detection = mp.solutions.face_detection
face_detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# FILE UPLOADER (Updated for more formats)
uploaded_file = st.file_uploader(
    " Drag and Drop Image Here",
    type=["jpg", "jpeg", "png", "webp", "bmp", "tiff"]
)

# PROCESS IMAGE
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    h, w, _ = image_bgr.shape

    results = face_detector.process(image_np)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            x1 = max(0, int(bbox.xmin * w) - 25)
            y1 = max(0, int(bbox.ymin * h) - 25)
            x2 = min(w, int((bbox.xmin + bbox.width) * w) + 25)
            y2 = min(h, int((bbox.ymin + bbox.height) * h) + 25)

            face = image_bgr[y1:y2, x1:x2]
            if face.size == 0: continue

            face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
            input_tensor = transform(face_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probs = F.softmax(outputs, dim=1)
                confidence, pred = torch.max(probs, dim=1)
                emotion = classes[pred.item()]
                conf_val = confidence.item() * 100

            # Draw labels
            label = f"{emotion}: {conf_val:.1f}%"
            cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(image_bgr, (x1, y1 - 35), (x2, y1), (0, 255, 0), -1)
            cv2.putText(image_bgr, label, (x1 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        final_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Prepare for Download
        final_image_pil = Image.fromarray(final_image)
        buf = io.BytesIO()
        final_image_pil.save(buf, format="PNG")
        byte_im = buf.getvalue()

        # Display
        col1, col2 = st.columns(2)
        with col1:
            st.subheader(" Original Image")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader(" Emotion Detection Result")
            st.image(final_image, use_container_width=True)
            st.download_button(
                label=" Download Result",
                data=byte_im,
                file_name="detected_emotion.png",
                mime="image/png"
            )
    else:
        st.warning("No face detected.")