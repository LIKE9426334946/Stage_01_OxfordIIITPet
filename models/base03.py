"""基于 MSBANet 的语义分割模型。原文 https://doi.org/10.1038/s41598-025-33943-2

在项目根目录运行
    python -m models.base03                  # 同一输入演示、导出 onnx/base03.onnx
    python -m models.base03 --train          # 项目数据与配置，使用 ImageNet 权重
    python -m models.base03 --train --no-pretrained  # 随机初始化编码器

model(images) 返回原图尺寸的 logits。二分类联合训练用
    logits, edge_logits = model(images, return_edge=True)
    loss = binary_boundary_loss(logits, edge_logits, masks)
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Encoder(nn.Module):
    """返回 1/4、1/8、1/16、1/32 四级特征，接受项目数据集的 [0, 1] 图像。"""

    def __init__(self, in_channels: int, pretrained: bool):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        if in_channels == 3:
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        else:
            # 非 RGB 输入按调用者的尺度使用，首层按通道平均后分配预训练权重。
            mean, std = [0.0] * in_channels, [1.0] * in_channels
            conv = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
            if pretrained:
                with torch.no_grad():
                    conv.weight.copy_(backbone.conv1.weight.sum(1, keepdim=True) / in_channels)
            backbone.conv1 = conv
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1), persistent=False)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4

    def forward(self, image: Tensor):
        x = self.stem((image - self.mean) / self.std)
        c1 = self.layer1(x)    # [B,  64, H/4,  W/4]
        c2 = self.layer2(c1)   # [B, 128, H/8,  W/8]
        c3 = self.layer3(c2)   # [B, 256, H/16, W/16]
        c4 = self.layer4(c3)   # [B, 512, H/32, W/32]
        return c1, c2, c3, c4


class MultiScaleMHSA(nn.Module):
    """MSBANet 的多尺度注意力。Q 保留空间网格，K、V 来自池化后的多尺度上下文。"""

    def __init__(self, channels, heads, dilations):
        super().__init__()
        self.heads = heads
        self.head_dim = channels // heads
        reduced = channels // 4
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1),
            nn.Conv2d(channels, reduced, 1), nn.ReLU6(),
            nn.Conv2d(reduced, channels, 1), nn.Sigmoid(),
        )
        self.reduce = nn.Conv2d(channels, reduced, 1)
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(reduced, reduced, 3, dilation=d, padding=d, groups=reduced),
                nn.Conv2d(reduced, channels, 1),
            )
            for d in dilations
        ])
        self.mix = nn.Conv2d(channels, channels, 1)
        self.context_pool = nn.AdaptiveAvgPool2d((8, 8))
        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)

    def split_heads(self, x):
        return x.reshape(x.shape[0], self.heads, self.head_dim, -1).transpose(-2, -1)

    def forward(self, x):
        reduced = self.reduce(x)
        m1, m2, m3 = (branch(reduced) for branch in self.branches)
        context = self.context_pool(x * self.mix(m1 + m2 + m3))
        q = self.split_heads(self.q_proj(x))         # [B, heads, h*w, d]
        k = self.split_heads(self.k_proj(context))   # [B, heads, 64, d]
        v = self.split_heads(self.v_proj(context))
        scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5
        attended = scores.softmax(dim=-1) @ v
        merged = attended.transpose(-2, -1).reshape_as(x)
        return self.out_proj(merged) + x * self.channel_gate(x)


class DynamicMConvGLU(nn.Module):
    """逐像素预测 3 个 softmax 权重，在 3×3、5×5、7×7 感受野间选择。"""

    def __init__(self, channels):
        super().__init__()
        self.gate_proj = nn.Conv2d(channels, channels, 1)
        self.value_proj = nn.Conv2d(channels, channels, 1)
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels)
        self.dw7 = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.scale_weights = nn.Conv2d(3 * channels, 3, 1)
        self.out_proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        u = self.gate_proj(x)
        f3, f5, f7 = self.dw3(u), self.dw5(u), self.dw7(u)
        weights = self.scale_weights(torch.cat((f3, f5, f7), dim=1)).softmax(dim=1)
        w3, w5, w7 = weights.split(1, dim=1)                # 各 [B, 1, h, w]
        gate = F.gelu(w3 * f3 + w5 * f5 + w7 * f7)
        return x + self.out_proj(gate * self.value_proj(x))


class MSTB(nn.Module):
    def __init__(self, channels, heads, dilations):
        super().__init__()
        self.mhsa = MultiScaleMHSA(channels, heads, dilations)
        self.bn1 = nn.BatchNorm2d(channels)
        self.glu = DynamicMConvGLU(channels)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = x + self.bn1(self.mhsa(x))
        return x + self.bn2(self.glu(x))


class DifferenceGuidedFusion(nn.Module):
    """用深、浅特征及其差异学习空间门控，控制浅层信息进入解码器的比例。"""

    def __init__(self, channels):
        super().__init__()
        self.deep_proj = nn.Conv2d(channels, channels, 1)
        self.skip_proj = nn.Conv2d(channels, channels, 1)
        self.gate = nn.Conv2d(3 * channels, 1, 1)
        self.fusion = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, deep, skip):
        deep = F.interpolate(deep, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        deep, skip = self.deep_proj(deep), self.skip_proj(skip)
        diff = (F.normalize(deep, dim=1, eps=1e-6) - F.normalize(skip, dim=1, eps=1e-6)).abs()
        weight = torch.sigmoid(self.gate(torch.cat((deep, skip, diff), dim=1)))
        return self.fusion(torch.cat((deep, weight * skip), dim=1))


class UncertaintyBoundaryHead(nn.Module):
    """粗分割熵 × 可监督边缘概率，决定局部残差修正的强度。"""

    def __init__(self, channels, out_channels):
        super().__init__()
        self.out_channels = out_channels
        self.max_entropy = math.log(2 if out_channels == 1 else out_channels)
        self.classifier = nn.Conv2d(channels, out_channels, 1)
        edge_channels = max(8, channels // 4)
        self.edge = nn.Sequential(
            nn.Conv2d(channels, edge_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(edge_channels, 1, 1),
        )
        self.refine = nn.Conv2d(channels, channels, 3, padding=1)

    def uncertainty(self, logits):
        # 在 FP32 中计算，logsigmoid / log_softmax 可处理接近 0 或 1 的概率。
        z = logits.float()
        if self.out_channels == 1:
            p = z.sigmoid()
            entropy = -(p * F.logsigmoid(z) + (1 - p) * F.logsigmoid(-z))
        else:
            log_p = z.log_softmax(dim=1)
            entropy = -(log_p.exp() * log_p).sum(dim=1, keepdim=True)
        return (entropy / self.max_entropy).clamp(0, 1).to(logits.dtype)

    def forward(self, x):
        coarse_logits = self.classifier(x)
        edge_logits = self.edge(x)                           # [B, 1, h, w]
        attention = self.uncertainty(coarse_logits) * edge_logits.sigmoid()
        refined = x + attention * self.refine(x)
        return self.classifier(refined), edge_logits         # 粗、细两次分类共享权重


class BaseModel_03(nn.Module):
    """ResNet-18 四级编码 + 四级 MSTB + 三级差异引导融合 + 边缘细化。"""

    def __init__(self, in_channels=3, out_channels=1, *, pretrained=False,
                 decoder_channels=128, heads=4):
        super().__init__()
        if min(in_channels, out_channels, heads) < 1 or decoder_channels < 4:
            raise ValueError("输入、输出、头数须为正数，解码宽度须至少为 4")
        if decoder_channels % heads:
            raise ValueError("decoder_channels 需要能被 heads 整除")
        self.encoder = ResNet18Encoder(in_channels, pretrained)
        c = decoder_channels
        self.projections = nn.ModuleList(nn.Conv2d(width, c, 1) for width in (64, 128, 256, 512))
        self.mstb4 = MSTB(c, heads, (1, 3, 5))
        self.fuse3 = DifferenceGuidedFusion(c)
        self.mstb3 = MSTB(c, heads, (3, 5, 7))
        self.fuse2 = DifferenceGuidedFusion(c)
        self.mstb2 = MSTB(c, heads, (5, 7, 9))
        self.fuse1 = DifferenceGuidedFusion(c)
        self.mstb1 = MSTB(c, heads, (7, 9, 11))
        self.head = UncertaintyBoundaryHead(c, out_channels)

    def forward(self, image: Tensor, return_edge: bool = False):
        features = self.encoder(image)
        p1, p2, p3, p4 = (proj(feat) for proj, feat in zip(self.projections, features))
        d4 = self.mstb4(p4)                       # H/32
        d3 = self.mstb3(self.fuse3(d4, p3))       # H/16
        d2 = self.mstb2(self.fuse2(d3, p2))       # H/8
        d1 = self.mstb1(self.fuse1(d2, p1))       # H/4
        logits, edge = self.head(d1)
        size = image.shape[-2:]
        logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        if return_edge:
            edge = F.interpolate(edge, size=size, mode="bilinear", align_corners=False)
            return logits, edge
        return logits                              # [B, out_channels, H, W] 原始分数


def binary_boundary_loss(logits: Tensor, edge_logits: Tensor, mask: Tensor,
                         edge_weight: float = 0.2) -> Tensor:
    """二分类 BCE + soft Dice 损失 + 边缘 BCE。mask 为 [B, 1, H, W] 的 0/1 标签。"""
    mask = mask.float()
    logits, edge_logits = logits.float(), edge_logits.float()
    p = logits.sigmoid()
    axes = (1, 2, 3)
    dice = (2 * (p * mask).sum(axes) + 1) / (p.sum(axes) + mask.sum(axes) + 1)
    # 3×3 邻域内最大值减最小值，提取轮廓两侧的像素。图像外忽略。
    dilated = F.max_pool2d(mask, 3, stride=1, padding=1)
    eroded = -F.max_pool2d(-mask, 3, stride=1, padding=1)
    edge_target = dilated - eroded
    region_loss = F.binary_cross_entropy_with_logits(logits, mask) + (1 - dice).mean()
    return region_loss + edge_weight * F.binary_cross_entropy_with_logits(edge_logits, edge_target)


def run_boundary_epoch(model, loader, device, threshold, optimizer=None):
    """沿用项目的二分类指标，在同一次前向中监督分割和边缘。"""
    from tqdm import tqdm
    from utils.metrics import BinarySegmentationMetrics

    training = optimizer is not None
    model.train(training)
    metrics = BinarySegmentationMetrics(device, threshold)
    total_loss, samples = 0.0, 0
    with torch.set_grad_enabled(training):
        for images, masks in tqdm(loader, desc="Train" if training else "Val"):
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits, edge_logits = model(images, return_edge=True)
            loss = binary_boundary_loss(logits, edge_logits, masks)
            if training:
                loss.backward()
                optimizer.step()
            metrics.update(logits, masks)
            total_loss += loss.item() * images.size(0)
            samples += images.size(0)
    return {"loss": total_loss / samples, **metrics.compute()}


def train_from_project(config_args, pretrained):
    """使用项目的配置、数据划分、指标和输出格式，单文件训练入口支持边缘监督。"""
    import csv
    from pathlib import Path

    import yaml
    from torch.utils.data import DataLoader

    from train import format_scores, set_seed
    from utils.config import load_config
    from utils.dataset import load_dataset

    config = load_config([*config_args, "--model", "base03"])
    training, dataset = config["training"], config["dataset"]
    if dataset["out_channels"] != 1:
        raise ValueError("项目的二分类数据和联合损失需要 dataset.out_channels=1")
    config["model"].update(pretrained=pretrained, decoder_channels=128, heads=4)
    set_seed(training["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BaseModel_03(dataset["in_channels"], 1, pretrained=pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    train_set, val_set = load_dataset(config)
    loader_args = dict(batch_size=training["batch_size"], num_workers=training.get("num_workers", 0),
                       pin_memory=device.type == "cuda")
    generator = torch.Generator().manual_seed(training["seed"])
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)

    root = Path(training["output_dir"]) / "base03"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
    threshold = config.get("metrics", {}).get("threshold", 0.5)
    best = -1.0
    names = ("loss", "iou", "miou", "dice", "accuracy", "precision", "recall")
    fields = ["epoch"] + [f"{split}_{name}" for split in ("train", "val") for name in names]
    print(f"base03 | {device} | {len(train_set)} train / {len(val_set)} val | {root}")
    with (root / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, training["epochs"] + 1):
            train_scores = run_boundary_epoch(model, train_loader, device, threshold, optimizer)
            val_scores = run_boundary_epoch(model, val_loader, device, threshold)
            print(f"Epoch {epoch}  Train {format_scores(train_scores)}  Val {format_scores(val_scores)}")
            row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_scores.items()},
                   **{f"val_{k}": v for k, v in val_scores.items()}}
            writer.writerow(row)
            file.flush()
            if val_scores["miou"] > best:
                best = val_scores["miou"]
                torch.save(model.state_dict(), root / "best.pth")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="BaseModel_03 前向演示、导出与二分类训练")
    parser.add_argument("--train", action="store_true", help="使用项目的 --config 和 --root 开始训练")
    parser.add_argument("--no-pretrained", action="store_true", help="训练时随机初始化 ResNet-18")
    options, project_args = parser.parse_known_args()
    if options.train:
        train_from_project(project_args, pretrained=not options.no_pretrained)
    else:
        if project_args:
            parser.error(f"未知的演示参数 {project_args}")
        torch.manual_seed(23)
        model = BaseModel_03(in_channels=3, out_channels=1, pretrained=False).eval()
        x = torch.rand(1, 3, 256, 256)
        output_path = Path("onnx/base03.onnx")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            logits = model(x)
            print(f"{tuple(x.shape)} -> {tuple(logits.shape)}，参数量 {sum(p.numel() for p in model.parameters()):,}")
            torch.onnx.export(
                model, (x,), str(output_path), input_names=["image"], output_names=["logits"],
                opset_version=18, dynamo=True, external_data=False,
            )
        print(f"ONNX 已导出到 {output_path.resolve()}")
