import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from model import MyModel1
from loss import MaskedMSELoss
from dataset import SignalDataset, pad_collate_fn
import random

# ------------- Hiperparaméterek ---------------------
learning_rate = 1e-3
batch_size = 16
weight_decay = 1e-4
num_epochs = 50
checkpoint_dir = "checkpoints"

os.makedirs(checkpoint_dir, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

#------------- Adatbetöltés, tanító és kiértékelő adatok szétválasztása ---------------------
full_dataset = SignalDataset('./data/train')
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size],generator=torch.Generator().manual_seed(SEED))

print(f"Tanító minták száma: {len(train_dataset)}")
print(f"Validációs minták száma: {len(val_dataset)}")

#------------- DataLoader létrehozása ---------------------
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=pad_collate_fn)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_collate_fn)

# ------------- Hardver kiválasztás ---------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Használt eszköz: {device}")

# ------------- Modell inicializálása ---------------------
model = MyModel1(in_channels=2, out_channels=4, base_channels=32)
model.to(device)

# ------------ Hibafüggvény és optimalizáló ---------------------
criterion = MaskedMSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


# ---------------- Tanítás (egy epoch) -------------------------------------
def train_one_epoch(model, train_loader):
    model.train()
    total_loss = 0.0

    progress_bar = tqdm(train_loader, desc="Tanítás", leave=False)

    for inputs, targets, masks in progress_bar:
        inputs = inputs.to(device)
        targets = targets.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        predictions = model(inputs)
        loss = criterion(predictions, targets, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix({"batch_loss": f"{loss.item():.5f}"})

    avg_train_loss = total_loss / len(train_loader)
    return avg_train_loss

# ----------------- Validáció -------------------------------------
def validate(model, val_loader):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for inputs, targets, masks in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            predictions = model(inputs)
            loss = criterion(predictions, targets, masks)

            total_loss += loss.item()

    avg_val_loss = total_loss / len(val_loader)
    return avg_val_loss

# ----------------- Modell tanítása és mentése -------------------------------------
def train_model(model, train_loader, val_loader):
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")
    #history = {"train_loss": [], "val_loss": []}

    log_dir = os.path.join(checkpoint_dir, "tensorboard_logs","run2")
    writer = SummaryWriter(log_dir=log_dir)

    for epoch in range(num_epochs):
        # 1 tanítási kör
        train_loss = train_one_epoch(model, train_loader)
        
        # 1 kör validáció
        val_loss = validate(model, val_loader)

        writer.add_scalar("Loss/Train", train_loss, epoch + 1)
        writer.add_scalar("Loss/Validation", val_loss, epoch + 1)

        # Eredmények
        print(f"Epoch [{epoch+1:03d}/{num_epochs:03d}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}", end="")

        # Legjobb modell elmentése
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(checkpoint_dir, "best_model.pt")
            torch.save({"epoch": epoch + 1, 
                        "model_state_dict": model.state_dict(), 
                        "optimizer_state_dict": optimizer.state_dict(), 
                        "val_loss": best_val_loss,
            }, checkpoint_path)
            print(f" -> [MENTVE] Új érték: {best_val_loss:.6f}")
        else:
            print()

    writer.close()
    print(f"\nA tanítás véget ért! Legjobb validációs hiba: {best_val_loss:.6f}")

if __name__ == "__main__":
    train_model(model, train_loader, val_loader)