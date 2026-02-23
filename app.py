import cv2
import numpy as np
import gradio as gr
from PIL import Image

AGE_BUCKETS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)", 
               "(25-32)", "(38-43)", "(48-53)", "(60-100)"]

class AgeDetector:
    def __init__(self):
        self.face_net = cv2.dnn.readNet(
            "models/res10_300x300_ssd_iter_140000.caffemodel",
            "models/deploy.prototxt"
        )
        self.age_net = cv2.dnn.readNet(
            "models/age_net.caffemodel",
            "models/age_deploy.prototxt"
        )

    def detect_faces(self, image):
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.face_net.setInput(blob)
        detections = self.face_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.7:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                faces.append((x1, y1, x2, y2, confidence))
        return faces

    def predict_age(self, face_img):
        blob = cv2.dnn.blobFromImage(
            face_img, 1.0, (227, 227),
            (78.4263377603, 87.7689143744, 114.895847746),
            swapRB=False
        )
        self.age_net.setInput(blob)
        age_preds = self.age_net.forward()
        age_idx = age_preds[0].argmax()
        return AGE_BUCKETS[age_idx], age_preds[0][age_idx]

    def process_image(self, image):
        if isinstance(image, Image.Image):
            image = np.array(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        output = image.copy()
        faces = self.detect_faces(image)

        if len(faces) == 0:
            return output, "No faces detected"

        results = []
        for i, (x1, y1, x2, y2, conf) in enumerate(faces):
            face = image[y1:y2, x1:x2]
            if face.size == 0:
                continue

            age_group, age_conf = self.predict_age(face)
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                output, f"Age: {age_group}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )
            results.append(f"Face {i+1}: {age_group} (confidence: {age_conf:.2f})")

        output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
        return output, "\n".join(results)

detector = AgeDetector()

def predict_age_from_image(image):
    if image is None:
        return None, "Please upload an image"
    try:
        return detector.process_image(image)
    except Exception as e:
        return None, f"Error: {str(e)}"

demo = gr.Interface(
    fn=predict_age_from_image,
    inputs=gr.Image(type="pil", label="Upload Image or Use Webcam"),
    outputs=[
        gr.Image(type="numpy", label="Detected Ages"),
        gr.Textbox(label="Results", lines=5)
    ],
    title="Age Detector from Face",
    description="Upload a photo to detect ages! Age Groups: 0-2, 4-6, 8-12, 15-20, 25-32, 38-43, 48-53, 60-100",
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    demo.launch()
