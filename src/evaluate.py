import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import random

from dataset import SignalDataset, pad_collate_fn
from model import MyModel1
from loss import MaskedMSELoss

CURRENT_DIR = Path(__file__).resolve().parent  
PROJECT_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "src" else CURRENT_DIR
sys.path.append(str(PROJECT_ROOT))

SEED = 42

def set_seed(seed: int = SEED):
    random.seed(seed)                 
    np.random.seed(seed)              
    torch.manual_seed(seed)            
    torch.cuda.manual_seed_all(seed)   

OUT_LABELS = [
    "LEFT: T1-T8 (HU --> SVK)",
    "LEFT: T9-T16 (SVK --> HU)",
    "RIGHT: T1-T8 (HU --> SVK)",
    "RIGHT: T9-T16 (SVK --> HU)"
]

AMP_THRESHOLD = 0.1
DT = 0.01   

def channel_metrics(y_true, y_pred, amp_threshold=AMP_THRESHOLD):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    amplitude = float(np.ptp(y_true))
    if amplitude < amp_threshold:
        return rmse, None          # R² nem értelmezhető
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return rmse, float(1 - ss_res / ss_tot)


def evaluate():
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    ckpt_path = PROJECT_ROOT / "checkpoints" / "best_model.pt"

    # súlyok betöltése
    model = MyModel1().to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    # teszt adatok betöltése
    test_dataset = PROJECT_ROOT / "data" / "test"
    test_dataset = SignalDataset(str(test_dataset))
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=pad_collate_fn)

    total_loss = 0.0
    criterion = MaskedMSELoss()

    n_ch = len(OUT_LABELS)
    ss_res = torch.zeros(n_ch, dtype=torch.float64)
    sum_y = torch.zeros(n_ch, dtype=torch.float64)
    sum_y2 = torch.zeros(n_ch, dtype=torch.float64)
    n_pts = torch.zeros(n_ch, dtype=torch.float64)

    d_ss_res = torch.zeros(n_ch, dtype=torch.float64)
    d_sum_y  = torch.zeros(n_ch, dtype=torch.float64)
    d_sum_y2 = torch.zeros(n_ch, dtype=torch.float64)
    d_n_pts  = torch.zeros(n_ch, dtype=torch.float64)

    with torch.no_grad():
        for x, y_true, mask in test_loader:
            x = x.to(device)
            y_true = y_true.to(device)
            mask = mask.to(device)

            y_pred = model(x)
            loss = criterion(y_pred, y_true, mask)
            total_loss += loss.item()

            m = mask.unsqueeze(1).expand_as(y_true).double()      # (B, 4, L)
            yt = y_true.double()
            yp = y_pred.double()
            ss_res += (((yp - yt) ** 2) * m).sum(dim=(0, 2)).cpu()
            sum_y  += (yt * m).sum(dim=(0, 2)).cpu()
            sum_y2 += ((yt ** 2) * m).sum(dim=(0, 2)).cpu()
            n_pts  += m.sum(dim=(0, 2)).cpu()

            # deriváltak 
            dyt = (yt[..., 2:] - yt[..., :-2]) / (2 * DT)
            dyp = (yp[..., 2:] - yp[..., :-2]) / (2 * DT)
            md = m[..., 2:] * m[..., :-2]
            d_ss_res += (((dyp - dyt) ** 2) * md).sum(dim=(0, 2)).cpu()
            d_sum_y  += (dyt * md).sum(dim=(0, 2)).cpu()
            d_sum_y2 += ((dyt ** 2) * md).sum(dim=(0, 2)).cpu()
            d_n_pts  += md.sum(dim=(0, 2)).cpu()

    avg_loss = total_loss / len(test_loader)
    RMSE = np.sqrt(avg_loss)

    rmse_ch = torch.sqrt(ss_res / n_pts)
    ss_tot = sum_y2 - sum_y ** 2 / n_pts
    r2_ch = 1 - ss_res / ss_tot

    d_rmse_ch = torch.sqrt(d_ss_res / d_n_pts)
    d_r2_ch = 1 - d_ss_res / (d_sum_y2 - d_sum_y ** 2 / d_n_pts)
    print("-" * 60)
    print(" Deriváltjelek csatornánként (normalizált egység / s):")
    for i, name in enumerate(OUT_LABELS):
        print(f"   {name:<28} RMSE = {d_rmse_ch[i]:.3f} | R² = {d_r2_ch[i]:.4f}")

    print("\n" + "=" * 60)
    print(f" VÉGLEGES TESZT EREDMÉNYEK:")
    print(f" -> Átlagos teszthiba (MSE Loss): {avg_loss:.6f}")
    print(f" -> Átlagos jelamplitúdó eltérés (RMSE): {RMSE:.4f}")
    print("-" * 60)
    print(" Csatornánként (teljes teszthalmaz, normalizált egység):")
    for i, name in enumerate(OUT_LABELS):
        print(f"   {name:<28} RMSE = {rmse_ch[i]:.4f} | R² = {r2_ch[i]:.4f}")
    print("=" * 60)

    MIN_RATIO = 0.8   # a jobb sávos jel legalább fele akkora legyen, mint a bal sávos
    NTH = 100        # hányadik ilyen mintát rajzolja ki (0, 1, 2, ...)

    set_seed()
    found = 0
    for idx in range(len(test_dataset)):
        x_sample, y_true_sample, t_arr = test_dataset[idx]
        y = y_true_sample.numpy()
        ratio = (np.ptp(y[2]) + np.ptp(y[3])) / (np.ptp(y[0]) + np.ptp(y[1]) + 1e-9)
        if ratio >= MIN_RATIO:
            if found == NTH:
                sample_idx = idx
                break
            found += 1

    with torch.no_grad():
        x_input = x_sample.unsqueeze(0).to(device)
        y_pred_sample = model(x_input).squeeze(0).cpu().numpy()

    x_np = x_sample.cpu().numpy()
    y_true_np = y_true_sample.cpu().numpy()

    fig, axs = plt.subplots(6, 1, figsize=(13, 9), sharex=True, sharey=True)

    in_labels = [
        "BEMENET: Kombinált T1-T8", 
        "BEMENET: Kombinált T9-T16"
    ]

    for i in range(2):
        axs[i].plot(t_arr, x_np[i], color="royalblue", linewidth=1.8)
        axs[i].set_title(in_labels[i], fontsize=11, fontweight="bold")
        axs[i].set_ylabel("Norm. érték")
        axs[i].grid(True, linestyle=":", alpha=0.6)

    for i in range(4):
        rmse, r2 = channel_metrics(y_true_np[i], y_pred_sample[i])
        r2_text = f"R² = {r2:.3f}" if r2 is not None else "R²: – (kis amplitúdó)"

        axs[i+2].plot(t_arr, y_true_np[i], label="Valós jel", color="black", linewidth=1.5, alpha=0.85)
        axs[i+2].plot(t_arr, y_pred_sample[i], label="Modell becslése", color="crimson", linestyle="--", linewidth=1.5)
        axs[i+2].set_title(f"{OUT_LABELS[i]} | RMSE = {rmse:.3f} | {r2_text}", fontsize=11, fontweight="bold")
        axs[i+2].set_ylabel("Norm. érték")
        axs[i+2].grid(True, linestyle=":", alpha=0.6)
        axs[i+2].legend(loc="upper right", fontsize=7)

    # ------------- deriváltak ugyanarra a mintára -------------
    dy_true = np.gradient(y_true_np, DT, axis=1)
    dy_pred = np.gradient(y_pred_sample, DT, axis=1)
    d_thr = 0.1 * np.ptp(dy_true, axis=1).max()   # R² küszöb: a legnagyobb derivált-kilengés 10%-a

    fig2, axs2 = plt.subplots(4, 1, figsize=(13, 8), sharex=True, sharey=True)
    for i in range(4):
        rmse, r2 = channel_metrics(dy_true[i], dy_pred[i], amp_threshold=d_thr)
        r2_text = f"R² = {r2:.3f}" if r2 is not None else "R²: – (kis amplitúdó)"
        axs2[i].plot(t_arr, dy_true[i], label="Valós jel deriváltja", color="black", linewidth=1.5, alpha=0.85)
        axs2[i].plot(t_arr, dy_pred[i], label="Becslés deriváltja", color="crimson", linestyle="--", linewidth=1.5)
        axs2[i].set_title(f"d/dt {OUT_LABELS[i]} | RMSE = {rmse:.2f} | {r2_text}", fontsize=11, fontweight="bold")
        axs2[i].set_ylabel("Norm. érték / s")
        axs2[i].grid(True, linestyle=":", alpha=0.6)
        axs2[i].legend(loc="upper right", fontsize=7)
    axs2[-1].set_xlabel("Idő [s]")
    fig2.suptitle(f"Deriváltjelek | Minta index: #{sample_idx}", fontsize=13)
    fig2.tight_layout()

    axs[-1].set_xlabel("Idő [s]")
    fig.suptitle(f"Eredmények | Minta index: #{sample_idx}", fontsize=13)
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate()