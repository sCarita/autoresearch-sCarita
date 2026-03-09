import os
import time
import torch
import torch.nn as nn
import torch.optim as optim

from prepare import make_dataloader, evaluate_logloss, evaluate_accuracy

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 0.0025
HIDDEN_SIZE = 68
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SmallMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_SIZE),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(HIDDEN_SIZE // 2, 1)
        )
        
    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train():
    print(f"Using device: {DEVICE}")
    train_loader = make_dataloader("train", batch_size=BATCH_SIZE)
    val_loader = make_dataloader("val", batch_size=BATCH_SIZE)
    
    # Dynamically determine input_dim from data
    x_sample, _ = next(iter(train_loader))
    input_dim = x_sample.shape[1]
    
    model = SmallMLP(input_dim).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.006)
    criterion = nn.BCEWithLogitsLoss()
    
    t_start = time.time()
    
    model.train()
    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            
            optimizer.zero_grad()
            # forward pass -> squeeze last dim to match targeting shape (Batch_size,)
            logits = model(x_batch).squeeze(-1)
            
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
                
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if epoch % 10 == 0 or epoch == EPOCHS:
            print(f"Epoch {epoch:03d} | Train Loss: {epoch_loss/len(train_loader):.4f}")
            
    t_end = time.time()
    
    # Evaluation
    val_logloss = evaluate_logloss(model, val_loader, device=DEVICE)
    val_accuracy = evaluate_accuracy(model, val_loader, device=DEVICE)
    
    print("-" * 30)
    print(f"val_logloss={val_logloss:.6f}")
    print(f"val_accuracy={val_accuracy:.6f}")
    print(f"training_seconds={(t_end - t_start):.2f}")

if __name__ == "__main__":
    train()
