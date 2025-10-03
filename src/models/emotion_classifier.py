# src/models/emotion_classifier.py
"""
EmotionClassifier wrapper for inference.
Uses a fine-tuned DistilBERT sequence classification model.
"""

from typing import List, Union
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

class EmotionClassifier:
    def __init__(self, model_dir: str, device: Union[str, torch.device] = None):
        """
        Load model + tokenizer from a directory (the same directory saved by HuggingFace Trainer.save_model).
        Args:
            model_dir: path to folder containing model and tokenizer
            device: "cpu" or "cuda" or None -> auto-detect
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

        # Label mapping for GoEmotions simplified (MVP uses 28 labels: 0..27)
        # If you used a custom mapping in training, override this accordingly.
        self.id2label = {
            0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 4: "approval",
            5: "caring", 6: "confusion", 7: "curiosity", 8: "desire", 9: "disappointment",
            10: "disapproval", 11: "disgust", 12: "embarrassment", 13: "excitement",
            14: "fear", 15: "gratitude", 16: "grief", 17: "joy", 18: "negative", 19: "neutral",
            20: "optimism", 21: "pride", 22: "realization", 23: "relief", 24: "remorse",
            25: "sadness", 26: "surprise", 27: "neutral_alt"
        }

    def predict(self, texts: Union[str, List[str]], max_length: int = 128, top_k: int = 1):
        """
        Predict emotion label(s) for input text or list of texts.
        Returns a list of dicts: {"label": LABEL, "score": PROB}
        """
        single = False
        if isinstance(texts, str):
            texts = [texts]
            single = True

        enc = self.tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = self.model(**enc)
            logits = outputs.logits  # shape (batch, num_labels)
            probs = torch.softmax(logits, dim=-1)

        results = []
        for p in probs.cpu():
            top = torch.topk(p, k=top_k)
            items = []
            for idx, score in zip(top.indices.tolist(), top.values.tolist()):
                label = self.id2label.get(idx, str(idx))
                items.append({"label": label, "score": float(score)})
            results.append(items if top_k > 1 else items[0])

        return results[0] if single else results

if __name__ == "__main__":
    # quick smoke test (ensure you have a trained model at ./saved_model for inference)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="saved_model", help="directory with saved model/tokenizer")
    parser.add_argument("--text", type=str, default="I feel so happy and proud of this achievement!", help="example text")
    args = parser.parse_args()

    cls = EmotionClassifier(args.model_dir)
    print(cls.predict(args.text, top_k=3))
