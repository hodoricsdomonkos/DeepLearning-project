import torch
import torch.nn as nn

class MaskedMSELoss(nn.Module):# hibaszámítás csak a valós mérési pontokra
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        #
        if mask.dim() == 2:
            mask = mask.unsqueeze(1)

        #
        mask = mask.expand_as(pred)

        # hiba
        squared_diff = (pred - target) ** 2

        # paddingen kívül nincs tanítás
        masked_squared_diff = squared_diff * mask

        # 
        loss = masked_squared_diff.sum() / (mask.sum() + self.eps)

        return loss