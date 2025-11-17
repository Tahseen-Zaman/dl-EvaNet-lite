import torch
import torch.nn as nn
from .unet import DoubleConv, Down, Up


class DEMEncoder(nn.Module):
    """
    Lightweight DEM encoder to produce features at multiple scales
    for gating. Assumes input (B,1,H,W).
    """
    def __init__(self, base_channels=16):
        super().__init__()
        self.conv1 = DoubleConv(1, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 4)

    def forward(self, dem):
        d1 = self.conv1(dem)
        d2 = self.down1(d1)
        d3 = self.down2(d2)
        d4 = self.down3(d3)
        return d1, d2, d3, d4


class EvaNetLite(nn.Module):
    def __init__(
        self,
        in_channels=3,
        dem_channels=1,
        base_channels=32,
        dem_mode: str = "gating",  # or "concat"
    ):
        super().__init__()
        self.dem_mode = dem_mode

        if dem_mode == "concat":
            in_ch_total = in_channels + dem_channels
            self.inc = DoubleConv(in_ch_total, base_channels)
            self.dem_encoder = None
        else:
            # image-only encoder; DEM separate
            self.inc = DoubleConv(in_channels, base_channels)
            self.dem_encoder = DEMEncoder(base_channels=base_channels // 2)

        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 8)

        self.up1 = Up(base_channels * 16, base_channels * 4)
        self.up2 = Up(base_channels * 8, base_channels * 2)
        self.up3 = Up(base_channels * 4, base_channels)
        self.up4 = Up(base_channels * 2, base_channels)
        self.outc = nn.Conv2d(base_channels, 1, kernel_size=1)

        if dem_mode == "gating":
            # gates at each decoder scale using DEM features
            dem_ch = base_channels // 2
            self.gate4 = nn.Conv2d(dem_ch * 4, base_channels * 8, kernel_size=1)
            self.gate3 = nn.Conv2d(dem_ch * 4, base_channels * 4, kernel_size=1)
            self.gate2 = nn.Conv2d(dem_ch * 2, base_channels * 2, kernel_size=1)
            self.gate1 = nn.Conv2d(dem_ch, base_channels, kernel_size=1)

    def _apply_gate(self, x, dem_feat, gate_layer):
        # dem_feat spatially resized to x
        if dem_feat.size()[2:] != x.size()[2:]:
            dem_feat = nn.functional.interpolate(
                dem_feat, size=x.size()[2:], mode="bilinear", align_corners=False
            )
        g = torch.sigmoid(gate_layer(dem_feat))
        return x * (1.0 + g)

    def forward(self, img, dem):
        """
        img: (B,3,H,W)
        dem: (B,1,H,W)
        """
        if self.dem_mode == "concat":
            x = torch.cat([img, dem], dim=1)
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)
            x5 = self.down4(x4)
            # normal U-Net from here
            x = self.up1(x5, x4)
            x = self.up2(x, x3)
            x = self.up3(x, x2)
            x = self.up4(x, x1)
            logits = self.outc(x)
            return logits

        # DEM gating mode
        d1, d2, d3, d4 = self.dem_encoder(dem)

        x1 = self.inc(img)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # decoder with gating on encoder outputs
        # deepest gate
        x4_g = self._apply_gate(x4, d4, self.gate4)
        x = self.up1(x5, x4_g)

        x3_g = self._apply_gate(x3, d3, self.gate3)
        x = self.up2(x, x3_g)

        x2_g = self._apply_gate(x2, d2, self.gate2)
        x = self.up3(x, x2_g)

        x1_g = self._apply_gate(x1, d1, self.gate1)
        x = self.up4(x, x1_g)

        logits = self.outc(x)
        return logits
