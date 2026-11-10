import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset import SignalDataset, pad_collate_fn
from model import MyModel1
from loss import MaskedMSELoss

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
sys.path.append(str(PROJECT_ROOT))

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    ckpt_path = PROJECT_ROOT / "checkpoints" / "best_model.pt"

    # súlyok betöltése
    model = MyModel1().to(device)
    # HELYETTE EZT HASZNÁLD:
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    #teszt adatok betöltése
    test_dataset = PROJECT_ROOT / "data" / "test"
    test_dataset = SignalDataset(str(test_dataset))
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=pad_collate_fn)

    total_loss = 0.0
    criterion = MaskedMSELoss()

    with torch.no_grad():
        for x, y_true, mask in test_loader:
            x = x.to(device)
            y_true = y_true.to(device)
            mask = mask.to(device)

            y_pred = model(x)
            loss = criterion(y_pred, y_true, mask)
            total_loss += loss.item()

        avg_loss = total_loss / len(test_loader)
        rmse = np.sqrt(avg_loss)

        print("\n" + "=" * 50)
        print(f" VÉGLEGES TESZT EREDMÉNYEK:")
        print(f" -> Átlagos teszthiba (MSE Loss): {avg_loss:.6f}")
        print(f" -> Átlagos jelamplitúdó eltérés (RMSE): {rmse:.4f}")
        print("=" * 50)

        # egy minta vizuális ellenőrzése
        sample_idx = 0
        x_sample, y_true_sample, t_arr  = test_dataset[sample_idx]       

        with torch.no_grad():
            x_input = x_sample.unsqueeze(0).to(device) 
            y_pred_sample = model(x_input).squeeze(0).cpu().numpy()

        x_np = x_sample.cpu().numpy()
        y_true_np = y_true_sample.cpu().numpy()

        fig, axs = plt.subplots(6, 1, figsize=(13, 9), sharex=True)

        in_labels = [
            "BEMENET: T1-T8 (Bal + Jobb sáv összege)", 
            "BEMENET: T9-T16 (Bal + Jobb sáv összege)"
        ]

        for i in range(2):
            axs[i].plot(t_arr, x_np[i], color="royalblue", linewidth=1.8, label="Szenzorcsoport jele (Modell bemenete)")
            axs[i].set_title(in_labels[i], fontsize=11, fontweight="bold")
            axs[i].set_ylabel("Norm. érték")
            axs[i].grid(True, linestyle=":", alpha=0.6)
            axs[i].legend(loc="upper right")

        out_labels = [
            "KIMENET: Bal sáv - T1..T8",
            "KIMENET: Bal sáv - T9..T16",
            "KIMENET: Jobb sáv - T1..T8",
            "KIMENET: Jobb sáv - T9..T16"
        ]

        for i in range(4):
            ss_res =np.sum((y_true_np[i] - y_pred_sample[i])**2)
            ss_tot = np.sum((y_true_np[i] - np.mean(y_true_np[i]))**2)
            R2 = 1 - (ss_res / ss_tot)

            axs[i+2].plot(t_arr, y_true_np[i], label="Valós jel", color="black", linewidth=1.5, alpha=0.85)
            axs[i+2].plot(t_arr, y_pred_sample[i], label="Modell becslése", color="crimson", linestyle="--", linewidth=1.5)
            axs[i+2].set_title(f"{out_labels[i]} | R² = {R2:.3f}", fontsize=11, fontweight="bold")
            axs[i+2].set_ylabel("Norm. érték")
            axs[i+2].grid(True, linestyle=":", alpha=0.6)

        axs[-1].set_xlabel("Relatív idő [másodperc]")
        plt.suptitle(f"Kiértékelés | Minta index: #{sample_idx}", fontsize=13)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    evaluate()
