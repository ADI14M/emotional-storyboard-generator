# src/data/loader.py
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def load_goemotions(split_ratio=0.8):
    """
    Load GoEmotions dataset for training emotion classifier.
    Returns train and test DataFrames.
    """
    dataset = load_dataset("go_emotions", "simplified")  # 27 emotion labels + neutral
    texts = dataset["train"]["text"]
    labels = dataset["train"]["labels"]

    df = pd.DataFrame({"text": texts, "labels": labels})
    
    # Multi-label -> single-label (pick first for simplicity)
    df["label"] = df["labels"].apply(lambda x: x[0] if len(x) > 0 else 27)  
    
    train_df, test_df = train_test_split(df[["text", "label"]], 
                                         test_size=1-split_ratio, 
                                         random_state=42)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


if __name__ == "__main__":
    train, test = load_goemotions()
    print("Train samples:", len(train))
    print("Test samples:", len(test))
    print(train.head())
