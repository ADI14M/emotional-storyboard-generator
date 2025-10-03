import os
from PIL import Image, ImageDraw, ImageFont
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import joblib

MODEL_DIR = "saved_model"
OUTPUT_DIR = "storyboard_outputs"

# Load classifier
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

# Map emotions → color theme
EMOTION_COLORS = {
    "joy": (255, 223, 0),       # yellow
    "sadness": (135, 206, 235), # light blue
    "anger": (255, 69, 58),     # red
    "fear": (72, 61, 139),      # dark purple
    "disgust": (85, 107, 47),   # dark olive
    "surprise": (255, 140, 0),  # orange
    "neutral": (200, 200, 200)  # grey
}

def predict_emotion(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**enc)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_id = torch.argmax(probs, dim=1).item()
        return label_encoder.inverse_transform([pred_id])[0]

def create_panel(sentence, emotion, idx, width=800, height=250):
    """Create a single panel image object (not saved yet)."""
    img = Image.new("RGB", (width, height), EMOTION_COLORS.get(emotion, (255, 255, 255)))
    draw = ImageDraw.Draw(img)

    # Use safe font
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    draw.text((20, 30), f"Scene {idx}", font=font, fill="black")
    draw.text((20, 80), f"Sentence: {sentence}", font=font, fill="black")
    draw.text((20, 160), f"Emotion: {emotion}", font=font, fill="black")

    return img

def generate_storyboard(story_text):
    # Simple sentence split (no nltk needed)
    sentences = [s.strip() for s in story_text.split(".") if s.strip()]
    panels = []

    for i, sentence in enumerate(sentences, 1):
        emotion = predict_emotion(sentence)
        print(f"[Panel {i}] {sentence} -> {emotion}")
        panel = create_panel(sentence, emotion, i)
        panels.append(panel)

    # Combine panels vertically
    total_height = sum(p.height for p in panels)
    sheet = Image.new("RGB", (panels[0].width, total_height), (255, 255, 255))

    y_offset = 0
    for p in panels:
        sheet.paste(p, (0, y_offset))
        y_offset += p.height

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, "storyboard_sheet.png")
    sheet.save(out_path)
    print(f"✅ Storyboard saved as {out_path}")

if __name__ == "__main__":
    story = """
    A little girl was walking in the park. 
    She suddenly saw a scary shadow behind the trees. 
    Frightened, she started running quickly. 
    Then, she met her friends and felt happy again.
    """
    generate_storyboard(story)
