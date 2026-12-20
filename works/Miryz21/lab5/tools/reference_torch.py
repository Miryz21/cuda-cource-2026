#!/usr/bin/env python3
"""Библиотечный эталон для отчёта lab5: та же архитектура (5 свёрточных +
3 линейных слоя, LayerNorm по 512 признаков), те же данные, инициализация
He-normal и расписание lr, что в CUDA-версии; torch/cuDNN на том же GPU.
Печатает loss и точность по эпохам, итог — test top-1 и время обучения
(сравнение с CUDA-обучением из lab5.md «при сопоставимых условиях»).

Запуск (из works/Miryz21/lab5; python с torch и numpy):
  python tools/reference_torch.py [--augment] [--epochs N] [--lr X]
                                  [--batch-size N] [--seed N] [--device cuda]
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

# Формат записи CIFAR-100 из задания: coarse, fine, затем R, G, B по 1024.
RECORD_SIZE = 3074
IMAGE_SIZE = 32
CHANNELS = 3
NUM_CLASSES = 100
CROP_PAD = 4  # пад поля crop'а: смещения 0..8 в поле 40x40 (как в prepare.cu)
# Те же константы, что в include/config.h (посчитаны по train-части).
NORM_MEAN = np.array([0.506916, 0.486303, 0.440760], dtype=np.float32)
NORM_STD = np.array([0.267468, 0.256565, 0.276287], dtype=np.float32)


def load_split(path: str):
    """Читает бинарный датасет: пиксели в [0, 1] (N, 3, 32, 32) и fine-метки."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == 0 or raw.size % RECORD_SIZE != 0:
        raise ValueError(f"некорректный датасет: {path}")
    records = raw.reshape(-1, RECORD_SIZE)
    fine = torch.from_numpy(records[:, 1].astype(np.int64))
    pixels = records[:, 2:].reshape(-1, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)
    return torch.from_numpy(pixels.astype(np.float32) / 255.0), fine


def normalize(pixels: torch.Tensor) -> torch.Tensor:
    """(пиксель - mean) / std по каналам — как PrepareBatch в prepare.cu."""
    mean = torch.from_numpy(NORM_MEAN)[None, :, None, None]
    std = torch.from_numpy(NORM_STD)[None, :, None, None]
    return (pixels - mean) / std


class ReferenceNet(torch.nn.Module):
    """AlexNet-style из таблицы lab5.md; pool после ReLU у свёрток 0, 1 и 4."""

    def __init__(self):
        super().__init__()
        # (фильтров, ядро, пад, pool после ReLU).
        convs = [
            (64, 3, 1, True),
            (192, 5, 2, True),
            (384, 3, 1, False),
            (256, 3, 1, False),
            (256, 3, 1, True),
        ]
        self.convs = torch.nn.ModuleList()
        self.pools = [pool for _filters, _kernel, _pad, pool in convs]
        channels = CHANNELS
        for filters, kernel, pad, _pool in convs:
            self.convs.append(torch.nn.Conv2d(channels, filters, kernel, padding=pad))
            channels = filters
        # Flatten: 256*4*4 = 4096; дальше как в net.cuh (Linear1+LN+ReLU, ...).
        self.linear1 = torch.nn.Linear(256 * 4 * 4, 512)
        self.norm = torch.nn.LayerNorm(512, eps=1e-5)
        self.linear2 = torch.nn.Linear(512, 256)
        self.linear3 = torch.nn.Linear(256, NUM_CLASSES)

    def forward(self, x):
        for i, conv in enumerate(self.convs):
            x = F.relu(conv(x))
            if self.pools[i]:
                x = F.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.norm(self.linear1(x)))
        x = F.relu(self.linear2(x))
        return self.linear3(x)


def init_he(model: ReferenceNet, seed: int) -> None:
    """He-normal по fan_in (как InitRandomWeights в net.cu); смещения — нули."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                fan_in = (
                    module.weight[0].numel()
                    if isinstance(module, torch.nn.Conv2d)
                    else module.in_features
                )
                module.weight.normal_(0, (2.0 / fan_in) ** 0.5, generator=generator)
                module.bias.zero_()
        model.norm.weight.fill_(1.0)
        model.norm.bias.zero_()


def lr_at_epoch(epoch: int, epochs: int, base_lr: float) -> float:
    """То же ступенчатое расписание, что LrAtEpoch в train.cu."""
    if epoch >= epochs * 17 // 20:
        return base_lr * 0.25
    if epoch >= epochs * 3 // 5:
        return base_lr * 0.5
    return base_lr


def augment_batch(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Crop 32x32 из поля 40x40 и горизонтальный flip (схема как в prepare.cu).

    batch — пиксели в [0, 1]; вне исходного изображения ноль (поле).
    """
    padded = F.pad(batch, (CROP_PAD,) * 4)
    count = batch.shape[0]
    dy = torch.randint(0, 2 * CROP_PAD + 1, (count,), generator=generator)
    dx = torch.randint(0, 2 * CROP_PAD + 1, (count,), generator=generator)
    flip = torch.randint(0, 2, (count,), generator=generator).bool()
    rows = torch.arange(IMAGE_SIZE)
    # Координаты пикселя crop'а (y, x) в поле: (y + dy, mirror(x) + dx).
    sy = rows[None, :] + dy[:, None]
    mirrored = torch.where(flip[:, None], IMAGE_SIZE - 1 - rows[None, :], rows[None, :])
    sx = mirrored + dx[:, None]
    n_idx = torch.arange(count)[:, None, None, None]
    c_idx = torch.arange(CHANNELS)[None, :, None, None]
    y_idx = sy[:, None, :, None]  # (N, 1, 32, 1) — ось высоты
    x_idx = sx[:, None, None, :]  # (N, 1, 1, 32) — ось ширины
    return padded[n_idx, c_idx, y_idx, x_idx]


def evaluate(model, pixels, fine, batch_size: int, device) -> float:
    """Top-1 accuracy по датасету кусками; веса не меняются."""
    model.eval()
    correct = 0
    with torch.no_grad():
        for begin in range(0, len(fine), batch_size):
            end = begin + batch_size
            chunk = normalize(pixels[begin:end]).to(device)
            preds = model(chunk).argmax(dim=1).cpu()
            correct += int((preds == fine[begin:end]).sum())
    model.train()
    return correct / len(fine)


def main() -> int:
    parser = argparse.ArgumentParser(description="эталон torch для lab5")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)
    device = torch.device(args.device)
    train_pixels, train_fine = load_split(f"{args.data_dir}/train.bin")
    val_pixels, val_fine = load_split(f"{args.data_dir}/val.bin")
    test_pixels, test_fine = load_split(f"{args.data_dir}/test.bin")

    model = ReferenceNet()
    init_he(model, args.seed)  # инициализация на CPU: генератор там же
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    shuffle_gen = torch.Generator().manual_seed(args.seed)
    augment_gen = torch.Generator().manual_seed(args.seed + 1)

    start = time.monotonic()
    for epoch in range(args.epochs):
        order = torch.randperm(len(train_fine), generator=shuffle_gen)
        optimizer.param_groups[0]["lr"] = lr_at_epoch(epoch, args.epochs, args.lr)
        running_loss = 0.0
        for begin in range(0, len(order), args.batch_size):
            indices = order[begin : begin + args.batch_size]
            batch = train_pixels[indices]
            if args.augment:
                batch = augment_batch(batch, augment_gen)
            batch = normalize(batch).to(device)
            labels = train_fine[indices].to(device)
            loss = F.cross_entropy(model(batch), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss) * len(indices)
        epoch_loss = running_loss / len(train_fine)
        val_acc = evaluate(model, val_pixels, val_fine, args.batch_size, device)
        print(
            f"эпоха {epoch + 1}/{args.epochs}: loss {epoch_loss:.4f}, "
            f"val top-1 {val_acc:.4f}, время {time.monotonic() - start:.1f} с",
            flush=True,
        )

    test_acc = evaluate(model, test_pixels, test_fine, args.batch_size, device)
    total = time.monotonic() - start
    print(f"итог: test top-1 {test_acc:.4f}, обучение {total:.1f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
