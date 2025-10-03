import os
import torch
import joblib
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# 🚨 Must be first Streamlit command
st.set_page_config(page_title="🎬 Emotional Storyboard Generator", layout="wide")

# Paths
MODEL_DIR = "saved_model"
OUTPUT_DIR = "storyboard_outputs"

# ------------------ Load Classifier ------------------
@st.cache_resource
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
    return tokenizer, model, label_encoder

tokenizer, model, label_encoder = load_model()

# Emotion → color map
EMOTION_COLORS = {
    "joy": (255, 223, 0),
    "sadness": (135, 206, 235),
    "anger": (255, 69, 58),
    "fear": (72, 61, 139),
    "disgust": (85, 107, 47),
    "surprise": (255, 140, 0),
    "neutral": (200, 200, 200)
}

# Emotion → emoji map
EMOTION_EMOJIS = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😱",
    "disgust": "🤢",
    "surprise": "😮",
    "neutral": "😐"
}

def predict_emotion(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**enc)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_id = torch.argmax(probs, dim=1).item()
        return label_encoder.inverse_transform([pred_id])[0]

# ------------------ TEXT PANEL MODE ------------------
def create_text_panel(sentence, emotion, idx, width=800, height=250):
    img = Image.new("RGB", (width, height), EMOTION_COLORS.get(emotion, (255, 255, 255)))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    draw.text((20, 30), f"Scene {idx}", font=font, fill="black")
    draw.text((20, 80), f"Sentence: {sentence}", font=font, fill="black")
    draw.text((20, 160), f"Emotion: {emotion} {EMOTION_EMOJIS.get(emotion, '')}", font=font, fill="black")
    return img

# ------------------ FAKE AI IMAGE MODE (FAST) ------------------
def create_ai_panel(sentence, emotion, width=800, height=400):
    color = EMOTION_COLORS.get(emotion, (200, 200, 200))
    emoji = EMOTION_EMOJIS.get(emotion, "❓")

    img = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(img)

    try:
        font_big = ImageFont.truetype("arial.ttf", 40)
        font_small = ImageFont.truetype("arial.ttf", 24)
    except:
        font_big = ImageFont.load_default()
        font_small = ImageFont.load_default()

    # Add fake cinematic look
    draw.rectangle([10, 10, width - 10, height - 10], outline="black", width=3)

    # Scene text
    draw.text((20, 40), f"{emoji} {emotion.upper()}", font=font_big, fill="black")
    draw.text((20, 120), f"Scene: {sentence}", font=font_small, fill="black")

    return img

# ------------------ STORYBOARD GENERATOR ------------------
def generate_storyboard(story_text, mode="Text Panels", layout="Vertical", panel_width=800, panel_height=250):
    sentences = [s.strip() for s in story_text.split(".") if s.strip()]
    panels = []

    for i, sentence in enumerate(sentences, 1):
        emotion = predict_emotion(sentence)
        if mode == "AI Image Panels":
            panel = create_ai_panel(sentence, emotion, width=panel_width, height=panel_height)
        else:
            panel = create_text_panel(sentence, emotion, i, width=panel_width, height=panel_height)
        panels.append(panel)

    # Arrange layout
    if layout == "Vertical":
        total_height = sum(p.height for p in panels)
        sheet = Image.new("RGB", (panel_width, total_height), (255, 255, 255))
        y_offset = 0
        for p in panels:
            sheet.paste(p, (0, y_offset))
            y_offset += p.height
    elif layout == "Grid (2 per row)":
        cols = 2
        rows = (len(panels) + 1) // cols
        sheet = Image.new("RGB", (panel_width * cols, panel_height * rows), (255, 255, 255))
        for i, p in enumerate(panels):
            x = (i % cols) * panel_width
            y = (i // cols) * panel_height
            sheet.paste(p, (x, y))
    else:  # Grid 3 per row
        cols = 3
        rows = (len(panels) + 2) // cols
        sheet = Image.new("RGB", (panel_width * cols, panel_height * rows), (255, 255, 255))
        for i, p in enumerate(panels):
            x = (i % cols) * panel_width
            y = (i // cols) * panel_height
            sheet.paste(p, (x, y))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "storyboard_sheet.png")
    sheet.save(out_path)
    return out_path

# -------------------- STREAMLIT UI --------------------
st.title("🎬 Emotional Storyboard Generator")
st.write("Enter a story and generate a storyboard with emotions!")

# Sidebar controls
st.sidebar.header("⚙️ Settings")
mode = st.sidebar.radio("Mode", ["Text Panels", "AI Image Panels"], index=0)  # Default = fast
layout = st.sidebar.radio("Layout", ["Vertical", "Grid (2 per row)", "Grid (3 per row)"])
panel_width = st.sidebar.slider("Panel Width", 400, 1000, 800, step=50)
panel_height = st.sidebar.slider("Panel Height", 200, 600, 250, step=50)

# Story input
story_input = st.text_area("✍️ Enter your story here:", height=200)

if st.button("Generate Storyboard"):
    if not story_input.strip():
        st.error("Please enter a story first.")
    else:
        with st.spinner("Generating storyboard..."):
            result_path = generate_storyboard(
                story_input, 
                mode=mode, 
                layout=layout, 
                panel_width=panel_width, 
                panel_height=panel_height
            )
        st.success("✅ Storyboard generated successfully!")
        st.image(result_path, caption="Generated Storyboard", use_column_width=True)

        with open(result_path, "rb") as f:
            st.download_button(
                "📥 Download Storyboard",
                data=f,
                file_name="storyboard.png",
                mime="image/png"
            )
