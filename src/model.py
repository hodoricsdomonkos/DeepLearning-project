import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    # (Conv1d -> LeakyReLU) x 2
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(negative_slope = negative_slope, inplace = True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(negative_slope = negative_slope, inplace = True)
        )

    def forward(self, x: torch.Tensor ) -> torch.Tensor:
        return self.block(x)

class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool1d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels, negative_slope)
        )

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self.block(x)

class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose1d(in_channels, in_channels // 2, kernel_size=2, stride=2, bias=True)
        )

        self.conv = DoubleConv(in_channels, out_channels, negative_slope)

    def forward(self, x_deep: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_deep = self.up(x_deep)

        #!
        diff = x_skip.size(-1) - x_deep.size(-1)
        if diff != 0:
            pad_left = diff // 2
            pad_right = diff - pad_left
            x_deep = F.pad(x_deep, (pad_left, pad_right))

        x = torch.cat([x_skip, x_deep], dim=1)
        return self.conv(x)

class MyModel1(nn.Module):
    def __init__(self, in_channels: int = 2, out_channels: int = 4, base_channels: int = 32, negative_slope: float = 0.2):
        super().__init__()

        # Enkóder (Downsampling)
        self.inc = DoubleConv(in_channels, base_channels, negative_slope) 

        self.down1 = Down(base_channels, base_channels*2, negative_slope=negative_slope)# 32 -> 64

        self.down2 = Down(base_channels*2, base_channels*4, negative_slope=negative_slope)# 64 -> 128

        # Bottleneck / Szűk keresztmetszet (4. szint)
        self.bottleneck = Down(base_channels * 4, base_channels* 8, negative_slope=negative_slope)  # 128 -> 256 (L/8)
        
        # Dekóder (Upsampling + Skip kapcsolatok)
        self.up1 = Up(base_channels* 8, base_channels * 4, negative_slope=negative_slope)# 256 -> 128 (L/4)
        self.up2 = Up(base_channels * 4, base_channels * 2, negative_slope=negative_slope)# 128 -> 64  (L/2)
        self.up3 = Up(base_channels * 2, base_channels, negative_slope=negative_slope)# 64 -> 32  (L)
        
        # Végső lineáris vetítés a 4 célcsatornára (1x1 konvolúció, aktiváció nélkül)
        self.outc = nn.Conv1d(base_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder lefelé ág
        x1 = self.inc(x)         # (B, 32, L) -> Skip 1
        x2 = self.down1(x1)      # (B, 64, L/2) -> Skip 2
        x3 = self.down2(x2)      # (B, 128, L/4) -> Skip 3
        
        # Bottleneck
        x4 = self.bottleneck(x3) # (B, 256, L/8)
        
        # Decoder felfelé ág az átugró kapcsolatokkal
        x = self.up1(x4, x3)     # (B, 128, L/4)
        x = self.up2(x, x2)      # (B, 64, L/2)
        x = self.up3(x, x1)      # (B, 32, L)
        
        logits = self.outc(x)    # (B, 4, L)
        return logits




        