import os
import urllib.request
import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")
DATA_DIR = os.path.join(CACHE_DIR, "data")
DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
DATA_PATH = os.path.join(DATA_DIR, "titanic.csv")

def download_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print(f"Downloading Titanic dataset to {DATA_PATH}...")
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
        print("Download complete.")
    else:
        print(f"Dataset already exists at {DATA_PATH}.")

def preprocess_data():
    if not os.path.exists(DATA_PATH):
        download_data()
        
    df = pd.read_csv(DATA_PATH)
    
    # Target
    y = df['Survived'].values.astype(np.float32)
    
    # Features
    # Fill missing
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    
    # Map Sex
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    
    # One-hot encode Pclass and Embarked
    pclass_dummies = pd.get_dummies(df['Pclass'], prefix='Pclass')
    embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked')
    
    # Numeric features
    num_features = ['Age', 'Fare', 'SibSp', 'Parch']
    df[num_features] = (df[num_features] - df[num_features].mean()) / df[num_features].std()
    
    # Select features
    features = pd.concat([df['Sex'], df[num_features], pclass_dummies, embarked_dummies], axis=1)
    features = features.astype(np.float32)
    
    X = features.values
    return X, y

def get_tensors(split="train", val_ratio=0.2, seed=42):
    X, y = preprocess_data()
    
    # Random split
    np.random.seed(seed)
    indices = np.random.permutation(len(X))
    val_size = int(len(X) * val_ratio)
    
    train_idx, val_idx = indices[val_size:], indices[:val_size]
    
    if split == "train":
        idx = train_idx
    elif split == "val":
        idx = val_idx
    else:
        raise ValueError(f"Unknown split: {split}")
        
    X_tensor = torch.tensor(X[idx], dtype=torch.float32)
    y_tensor = torch.tensor(y[idx], dtype=torch.float32)
    return X_tensor, y_tensor

def make_dataloader(split="train", batch_size=32, val_ratio=0.2, seed=42):
    X, y = get_tensors(split=split, val_ratio=val_ratio, seed=seed)
    dataset = TensorDataset(X, y)
    shuffle = (split == "train")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def evaluate_logloss(model, dataloader, device="cpu"):
    """
    Evaluation helper that computes binary cross entropy (log loss)
    on the given dataloader.
    """
    model.eval()
    import torch.nn.functional as F
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            # Forward pass: shape (B, 1) or (B,) -> squeeze to (B,)
            logits = model(X_batch).squeeze(-1)
            # Prevent empty batch edge case
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            loss = F.binary_cross_entropy_with_logits(logits, y_batch, reduction='sum')
            total_loss += loss.item()
            total_samples += len(y_batch)
    return total_loss / total_samples

def evaluate_accuracy(model, dataloader, device="cpu"):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch).squeeze(-1)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            preds = (logits > 0).float()
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)
    return correct / total

if __name__ == "__main__":
    download_data()
    X, y = preprocess_data()
    print(f"Data shape: X={X.shape}, y={y.shape}")
    
    train_loader = make_dataloader("train")
    val_loader = make_dataloader("val")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print("Done! Ready to train.")
