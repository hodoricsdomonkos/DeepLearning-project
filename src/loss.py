import torch
import torch.nn as nn

class MaskedMSELoss(nn.Module):# hibaszámítás csak a valós mérési pontokra
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Ha a maszk alakja (B, L), kiegészítjük csatorna dimenzióval: (B, 1, L)
        if mask.dim() == 2:
            mask = mask.unsqueeze(1)

        # A maszkot kiterjesztjük a 4 csatornára (broadcasting)
        mask = mask.expand_as(pred)

        # Pontonkénti négyzetes hiba
        squared_diff = (pred - target) ** 2

        # Csak a valós mérési pontok megtartása, a padding nullázása
        masked_squared_diff = squared_diff * mask

        # Átlagolás a valós pontok számára (nem a teljes L hosszra)
        loss = masked_squared_diff.sum() / (mask.sum() + self.eps)

        return loss

'''
if __name__ == "__main__":
    # Önálló teszt futtatása
    criterion = MaskedMSELoss()

    batch_size, channels, length = 2, 4, 10
    pred = torch.zeros(batch_size, channels, length)
    target = torch.ones(batch_size, channels, length)

    # 1. minta: első 6 pont valós, utolsó 4 pont padding (0)
    # 2. minta: első 8 pont valós, utolsó 2 pont padding (0)
    mask = torch.zeros(batch_size, 1, length)
    mask[0, 0, :6] = 1.0
    mask[1, 0, :8] = 1.0

    # A valós pontokon a különbség négyzete (0 - 1)^2 = 1.0
    # A hibának pontosan 1.0-nak kell lennie, függetlenül a padding méretétől
    loss_val = criterion(pred, target, mask)

    print("--- Masked MSE Loss Teszt ---")
    print(f"Kiszámított Loss: {loss_val.item():.4f}")
    assert abs(loss_val.item() - 1.0) < 1e-5, "Hiba a veszteség számításában!"
    print("[SIKER] A maszkolás kizárta a paddingelt pontokat, a loss pontos.")
'''