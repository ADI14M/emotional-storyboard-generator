import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import joblib
import os

MODEL_DIR = "saved_model"

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

def predict(text):
    enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**enc)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred_id = torch.argmax(probs, dim=1).item()
        return label_encoder.inverse_transform([pred_id])[0], probs[0][pred_id].item()

if __name__ == "__main__":
    samples = [
        "I am feeling great today!",
        "He shouted angrily at his friend.",
        "She looked shocked when she saw the news.",
        "This food smells terrible.",
        "I feel so lonely right now."
    ]
    for s in samples:
        label, score = predict(s)
        print(f"{s} -> {label} ({score:.2f})")
