"""TwinStone-Net, part 2: the network and its loss.

slice -> two kidney windows -> shared small ConvNeXt (first stages of ConvNeXt-Tiny, ImageNet weights)
      -> evidence map (one value per 2 x 2 original pixels) -> pooling at several stone sizes, inside the
         kidney area only -> one score per kidney -> one score per slice

Sizes: s = stages 1-2, m = stages 1-2 + 3 blocks of stage 3, l = stages 1-2 + all 9 blocks of stage 3.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

BLOCKS = {"s": 0, "m": 3, "l": 9}


class ChannelNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n = nn.LayerNorm(c, eps=1e-6)

    def forward(self, x):
        return self.n(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class TwinStoneNet(nn.Module):
    def __init__(self, size="m", pretrained=True, stone_channels=True, kidney_only=True, pooling="sizes", width=96):
        super().__init__()
        f = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None).features
        self.stem, self.stage1, self.down1, self.stage2 = f[0], f[1], f[2], f[3]
        dims = [96, 192]
        self.down2 = self.stage3 = None
        if BLOCKS[size]:
            self.down2, self.stage3 = f[4], nn.Sequential(*list(f[5])[:BLOCKS[size]])
            dims.append(384)
        self.lateral = nn.ModuleList([nn.Sequential(ChannelNorm(d), nn.Conv2d(d, width, 1)) for d in dims])
        self.mix = nn.Sequential(nn.Conv2d(width, width, 7, padding=3, groups=width), ChannelNorm(width),
                                 nn.Conv2d(width, 2 * width, 1), nn.GELU(), nn.Conv2d(2 * width, width, 1))
        self.evidence = nn.Conv2d(width, 1, 1)
        nn.init.constant_(self.evidence.bias, -2.0)
        self.stone_channels, self.kidney_only, self.pooling = stone_channels, kidney_only, pooling
        self.outside = nn.Parameter(torch.tensor(2.0))        # how strongly evidence outside the kidney is reduced
        self.k = (2, 8, 32, 128)                              # cells averaged: tiny stone ... staghorn stone
        self.size_weight = nn.Parameter(torch.tensor([0.5, 0.5, 0.0, 0.0]))
        self.scale, self.bias = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(0.0))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    @torch.no_grad()
    def channels(self, x, kidney):
        """1 the picture, 2 brightness compared with this kidney, 3 small bright spots (white top-hat)."""
        x = x.float() / 255
        if not self.stone_channels:
            z = x.unsqueeze(1).expand(-1, 3, -1, -1)
        else:
            ref = []
            for a, m in zip(x, kidney):
                v = a[m > 127]
                ref.append(v.median() if v.numel() > 50 else a.median())
            ref = torch.stack(ref).view(-1, 1, 1)
            rel = ((x - ref) / 0.6 + 0.4).clamp(0, 1)
            smooth = F.avg_pool2d(x.unsqueeze(1), 3, 1, 1)
            big = lambda v: F.max_pool2d(F.max_pool2d(v, (25, 1), 1, (12, 0)), (1, 25), 1, (0, 12))
            opened = big(-big(-smooth))                       # bright spots narrower than 12 original pixels vanish here
            hat = ((smooth - opened).squeeze(1) / 0.6).clamp(0, 1)
            z = torch.stack([x, rel, hat], 1)
        return (z - self.mean) / self.std

    def forward(self, x, kidney, area):
        """x, kidney, area: uint8 [B, H, W]. Returns one score per kidney window and the evidence map."""
        z = self.channels(x, kidney).to(memory_format=torch.channels_last)
        f = [self.stage1(self.stem(z))]
        f.append(self.stage2(self.down1(f[0])))
        if self.stage3 is not None:
            f.append(self.stage3(self.down2(f[1])))
        h = self.lateral[-1](f[-1])
        for g, lat in zip(f[-2::-1], list(self.lateral)[-2::-1]):
            h = lat(g) + F.interpolate(h, size=g.shape[-2:], mode="bilinear", align_corners=False)
        h = h + self.mix(h)
        e = self.evidence(h).squeeze(1).float()               # [B, H/4, W/4]
        m = F.adaptive_avg_pool2d(area.unsqueeze(1).float() / 255, e.shape[-2:]).squeeze(1)
        inside = e - F.softplus(self.outside) * (1 - m) * 2 if self.kidney_only else e
        if self.pooling == "mean":
            s = (inside * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1) if self.kidney_only else inside.flatten(1).mean(1)
        else:
            top = inside.flatten(1).topk(max(self.k), 1).values
            s = torch.stack([top[:, :k].mean(1) for k in self.k], 1) @ self.size_weight.softmax(0)
        return self.scale * s + self.bias, inside


def slice_score(kidney_scores):
    """[B, 2] -> [B]. High when either kidney is high."""
    return torch.logsumexp(kidney_scores.float(), 1)


def twin_loss(net, b, smooth=0.05, w_pair=0.5, w_map=0.5, margin=2.0, autocast=None):
    """Slice loss on real slices + loss on inserted-stone twins + where-is-the-stone loss."""
    n = len(b["y"])
    has = b["has_twin"].bool()
    side = b["side"].long()
    x = b["x"].flatten(0, 1)
    sup = b["support"].flatten(0, 1)
    rows = torch.arange(n, device=x.device)
    if has.any():
        x = torch.cat([x, b["twin"][has]])
        sup = torch.cat([sup, b["support"][rows[has], side[has]]])
    with autocast:
        k, e = net(x, sup[:, 0], sup[:, 1])
    k = k.float()
    real = k[:2 * n].view(n, 2)
    z = slice_score(real)
    y = b["y"] * (1 - smooth) + 0.5 * smooth
    out = dict(slice=F.binary_cross_entropy_with_logits(z, y))
    if has.any():
        kt = k[2 * n:]
        r = rows[has]
        other = real[r, 1 - side[has]]
        zt = slice_score(torch.stack([kt, other], 1))
        out["twin"] = F.binary_cross_entropy_with_logits(zt, torch.full_like(zt, 1 - 0.5 * smooth))
        # Same kidney, with minus without the stone. Stays valid if the "no stone" label was wrong.
        out["pair"] = F.softplus(margin - (kt - real[r, side[has]])).mean()
        # The inserted stone's place is known exactly, so the map can be taught without any drawing by hand.
        t = F.adaptive_max_pool2d(b["twin_mask"][has].unsqueeze(1).float() / 255, e.shape[-2:]).squeeze(1)
        t = torch.where(t > 0.35, 1.0, torch.where(t < 0.05, 0.0, -1.0))     # soft rim ignored
        et, ep = e[2 * n:].float(), e[:2 * n].view(n, 2, *e.shape[-2:])[r, side[has]].float()
        on = (t == 1).flatten(1).float()
        off = (t == 0).flatten(1).float()
        l_on = (F.softplus(-et).flatten(1) * on).sum(1) / on.sum(1).clamp_min(1)
        hard = lambda v, w: (F.softplus(v).flatten(1) * w).topk(200, 1).values.mean(1)
        out["map"] = (l_on * (on.sum(1) > 0) + hard(et, off) + 0.5 * hard(ep, torch.ones_like(off))).mean()
    total = out["slice"] + 0.5 * out.get("twin", 0) + w_pair * out.get("pair", 0) + w_map * out.get("map", 0)
    return total, {k_: float(v.detach()) for k_, v in out.items()}, z.detach()


def count(net):
    return sum(p.numel() for p in net.parameters())
