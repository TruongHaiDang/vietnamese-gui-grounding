import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import mobilenet_v3_large
from transformers import AutoConfig, AutoModel, AutoTokenizer


class VisualPyramid(nn.Module):
    def __init__(self, checkpoint=None):
        super().__init__()
        backbone = mobilenet_v3_large()
        if checkpoint:
            backbone.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.features = backbone.features[:-1]
        self.lateral = nn.ModuleList(nn.Conv2d(c, 128, 1) for c in (40, 112, 160))

    def forward(self, image):
        levels = []
        for index, layer in enumerate(self.features):
            image = layer(image)
            if index in (6, 12, 15):
                levels.append(image)
        low, middle, high = [project(x) for project, x in zip(self.lateral, levels)]
        middle = middle + F.interpolate(high, size=middle.shape[-2:], mode="nearest")
        return low + F.interpolate(middle, size=low.shape[-2:], mode="nearest")


def positions(n):
    coordinates = torch.arange(n, dtype=torch.float32)
    frequency = 10000 ** (-torch.arange(32, dtype=torch.float32) / 32)
    angles = coordinates[:, None] * frequency
    axis = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return torch.cat((axis[None].expand(n, -1, -1), axis[:, None].expand(-1, n, -1)), dim=-1)


class WindowAttention(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.layer = nn.TransformerEncoderLayer(128, 4, 256, 0.1, batch_first=True)

    def forward(self, features, valid):
        batch, n, _, channels = features.shape
        # Pad on the top and left to shift window boundaries without wrapping.
        shift = self.shift
        end = (-n - shift) % 8
        x = F.pad(features, (0, 0, shift, end, shift, end))
        mask = F.pad(valid, (shift, end, shift, end))
        k = x.shape[1] // 8
        windows = x.reshape(batch, k, 8, k, 8, channels).permute(0, 1, 3, 2, 4, 5)
        windows = windows.reshape(-1, 64, channels)
        valid_windows = mask.reshape(batch, k, 8, k, 8).permute(0, 1, 3, 2, 4).reshape(-1, 64)
        key_mask = ~valid_windows
        key_mask[:, 0] &= valid_windows.any(dim=1)
        windows = self.layer(windows, src_key_padding_mask=key_mask)
        windows = windows.masked_fill(~valid_windows[..., None], 0)
        x = windows.reshape(batch, k, k, 8, 8, channels).permute(0, 1, 3, 2, 4, 5)
        return x.reshape(batch, k * 8, k * 8, channels)[:, shift:shift+n, shift:shift+n]


class Grounder(nn.Module):
    def __init__(self, config, pretrained=False):
        super().__init__()
        self.config = config
        self.vision = VisualPyramid(config["vision_weights"] if pretrained else None)
        source = config["text_model"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        if pretrained:
            self.text = AutoModel.from_pretrained(source, local_files_only=True)
        else:
            self.text = AutoModel.from_config(AutoConfig.from_pretrained(source, local_files_only=True))
        self.text_projection = nn.Linear(self.text.config.hidden_size, 128)
        self.ocr_geometry = nn.Linear(4, 128) if config["ocr"] and config["spatial"] else None
        channels = 128 + (129 if config["ocr"] else 0) + (128 if config["spatial"] else 0)
        self.fusion = nn.Linear(channels, 128)
        self.context = nn.ModuleList(WindowAttention(shift) for shift in (0, 4)) if config["context"] else nn.ModuleList()
        self.cross = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
        self.cross_dropout = nn.Dropout(0.1)
        self.cross_norm = nn.LayerNorm(128)
        self.ffn = nn.Sequential(nn.Linear(128, 256), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(256, 128), nn.Dropout(0.1))
        self.output_norm = nn.LayerNorm(128)
        self.heatmap = nn.Conv2d(128, 1, 1)
        nn.init.constant_(self.heatmap.bias, -2.19)
        self.offset = nn.Conv2d(128, 2, 1)
        self.register_buffer("pos", positions(config["resolution"] // 8), persistent=False)

    def encode(self, texts, device):
        tokens = self.tokenizer(texts, padding=True, truncation=True,
                                max_length=self.config["text_length"], return_tensors="pt").to(device)
        return self.text_projection(self.text(**tokens).last_hidden_state), tokens.attention_mask.bool()

    def align_ocr(self, samples, visual):
        batch, n, _, channels = visual.shape
        regions = [(i, region) for i, sample in enumerate(samples) for region in sample["ocr"]]
        summed = visual.new_zeros(batch, n, n, channels)
        counts = visual.new_zeros(batch, n, n, 1)
        for chunk in range(0, len(regions), 64):
            subset = regions[chunk:chunk + 64]
            tokens, mask = self.encode([region["text"] for _, region in subset], visual.device)
            pooled = (tokens * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            for embedding, (i, region) in zip(pooled, subset):
                transform = samples[i]["transform"]
                rows, columns = transform.cells(region["bbox"])
                if self.ocr_geometry is not None:
                    box = region["bbox"]
                    coords = (*transform.encode(box[:2]), *transform.encode(box[2:]))
                    embedding = embedding + self.ocr_geometry(visual.new_tensor(coords) / transform.size)
                summed[i, rows, columns] += embedding
                counts[i, rows, columns] += 1
        return summed / counts.clamp_min(1), (counts > 0).to(visual.dtype)

    def forward(self, samples):
        device = self.pos.device
        images = torch.stack([sample["pixels"] for sample in samples]).to(device)
        valid = torch.stack([sample["transform"].mask() for sample in samples]).to(device)
        visual = self.vision(images).permute(0, 2, 3, 1)
        batch, n, _, channels = visual.shape
        inputs = [visual]
        if self.config["ocr"]:
            inputs.extend(self.align_ocr(samples, visual))
        if self.config["spatial"]:
            inputs.append(self.pos.to(visual.dtype).expand(batch, -1, -1, -1))
        x = self.fusion(torch.cat(inputs, dim=-1)).masked_fill(~valid[..., None], 0)
        for layer in self.context:
            x = layer(x, valid)
        text, text_valid = self.encode([sample["instruction"] for sample in samples], device)
        x = x.reshape(batch, -1, channels)
        cross, _ = self.cross(x, text, text, key_padding_mask=~text_valid, need_weights=False)
        x = self.cross_norm(x + self.cross_dropout(cross))
        x = self.output_norm(x + self.ffn(x)).transpose(1, 2).reshape(batch, channels, n, n)
        return self.heatmap(x).squeeze(1), self.offset(x).sigmoid(), valid


def loss(outputs, samples, gaussian_radius=6, gaussian_sigma=2.):
    heatmap, offset, valid = outputs
    targets = torch.stack([sample["target"] for sample in samples])
    cells = targets.long()
    fractions = (targets - cells).to(device=offset.device, dtype=offset.dtype)
    cells = cells.to(heatmap.device)
    x, y = cells.unbind(1)
    index = torch.arange(len(samples), device=heatmap.device)
    grid = torch.arange(heatmap.shape[-1], device=heatmap.device)
    dx, dy = grid[None] - x[:, None], grid[None] - y[:, None]
    distance = dy[:, :, None].square() + dx[:, None, :].square()
    gaussian = torch.exp(-distance / (2 * gaussian_sigma ** 2))
    gaussian = gaussian.masked_fill(distance > gaussian_radius ** 2, 0)
    probability = heatmap.sigmoid()
    positive = F.softplus(-heatmap) * (1 - probability).square()
    negative = F.softplus(heatmap) * probability.square() * (1 - gaussian).pow(4)
    focal = torch.where(gaussian == 1, positive, negative).masked_fill(~valid, 0)
    return focal.sum() / len(samples) + F.l1_loss(offset[index, :, y, x], fractions)


def decode(outputs, samples):
    heatmap, offset, valid = outputs
    n = heatmap.shape[-1]
    cells = heatmap.masked_fill(~valid, -torch.inf).flatten(1).argmax(1)
    x, y = cells % n, cells // n
    index = torch.arange(len(samples), device=heatmap.device)
    points = (torch.stack((x, y), dim=1) + offset[index, :, y, x]) * 8
    return [sample["transform"].decode(point) for sample, point in zip(samples, points.tolist())]
