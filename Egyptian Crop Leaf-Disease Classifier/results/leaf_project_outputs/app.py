
import json
import cv2
import numpy as np
import gradio as gr
from tensorflow import keras

model = keras.models.load_model("model.keras")
classes = json.load(open("labels.json"))
threshold = json.load(open("config.json"))["threshold"]

def diagnose(rgb):
    if rgb is None:
        return "Please upload a photo."
    h, w = rgb.shape[:2]
    s = min(h, w)
    rgb = rgb[(h - s)//2:(h + s)//2, (w - s)//2:(w + s)//2]
    x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    p = model.predict(x[None], verbose=0)[0]
    top = p.argsort()[::-1][:3]
    lines = [f"{classes[i].replace('_', ' ')}: {p[i]:.0%}" for i in top]
    head = "Not sure: retake the photo or ask an expert." if p.max() < threshold else "Likely: " + lines[0]
    return head + "\n\nTop 3:\n" + "\n".join(lines)

demo = gr.Interface(diagnose, gr.Image(type="numpy", label="Tomato leaf photo"),
                    gr.Textbox(label="Diagnosis"), title="Tomato Leaf-Disease Classifier",
                    description="Student project. Not a substitute for an agricultural expert.")
