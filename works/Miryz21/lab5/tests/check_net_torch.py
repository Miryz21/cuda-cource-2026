#!/usr/bin/env python3
"""Сверка сети lab5 с torch-эталоном той же архитектуры.

Читает DUMP-строки из вывода tests/test_net (веса, активации, срезы
градиентов), пересобирает сеть в torch, считает forward и backward через
autograd и сравнивает тензоры. Архитектура фиксируется config.h:
5 свёрточных слоёв с pool после ReLU у 0, 1, 4; Linear1(512)+LayerNorm+ReLU,
Linear2(256)+ReLU, Linear3(100); loss — среднее cross-entropy по батчу.

Коды выхода: 0 — совпадение; 1 — расхождение; 2 — ошибка запуска теста.
"""

import pathlib
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "test_net"

# Конфигурация из config.h (порядок сегментов — enum Segment в net.cuh).
CONV_FILTERS = [64, 192, 384, 256, 256]
CONV_KERNEL = [3, 5, 3, 3, 3]
CONV_PAD = [1, 2, 1, 1, 1]
CONV_POOL = [True, True, False, False, True]
CONV_IN_CHANNELS = [3, 64, 192, 384, 256]
STAGE_SIZE = [16, 8, 8, 8, 4]
FLATTEN_DIM = CONV_FILTERS[4] * STAGE_SIZE[4] * STAGE_SIZE[4]
LIN1_OUT = 512
LIN2_OUT = 256
NUM_CLASSES = 100
LN_EPS = 1e-5
BATCH = 2

FWD_TOL = 2e-3  # относительная погрешность активаций cuDNN против torch
GRAD_TOL = 1e-2  # относительная погрешность градиентов (глубже накопление)


def load_dumps() -> dict:
    """Запускает тест и разбирает DUMP-строки в словари tag -> числа."""
    if not BIN.exists():
        print(
            f"нет бинарника {BIN}: соберите через tests/run_tests.sh",
            file=sys.stderr,
        )
        sys.exit(2)
    result = subprocess.run([BIN], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(f"тест завершился с кодом {result.returncode}", file=sys.stderr)
        sys.exit(2)
    dumps = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == "DUMP":
            dumps[parts[1]] = [float(value) for value in parts[2:]]
    return dumps


def tensor(values, *shape) -> torch.Tensor:
    """Список чисел в тензор заданной формы."""
    return torch.tensor(values, dtype=torch.float32).reshape(*shape)


def split_params(dumps: dict) -> dict:
    """Разбирает w_params по сегментам meta_sizes в torch-тензоры."""
    sizes = [int(value) for value in dumps["meta_sizes"]]
    flat = torch.tensor(dumps["w_params"], dtype=torch.float32)
    # Порядок сегментов: w0, b0, w1, b1, ..., lin1_w, lin1_b, gamma, beta,
    # lin2_w, lin2_b, lin3_w, lin3_b (enum Segment в net.cuh).
    ordered = []
    for i in range(5):
        ordered.append((f"conv{i}_w", sizes[2 * i]))
        ordered.append((f"conv{i}_b", sizes[2 * i + 1]))
    ordered += [
        ("lin1_w", sizes[10]),
        ("lin1_b", sizes[11]),
        ("ln_gamma", sizes[12]),
        ("ln_beta", sizes[13]),
        ("lin2_w", sizes[14]),
        ("lin2_b", sizes[15]),
        ("lin3_w", sizes[16]),
        ("lin3_b", sizes[17]),
    ]
    parts = {}
    offset = 0
    for name, size in ordered:
        parts[name] = flat[offset : offset + size].clone()
        offset += size
    if offset != flat.numel():
        raise SystemExit("meta_sizes не покрывают w_params")
    return parts


def forward(params: dict, x: torch.Tensor, labels: torch.Tensor):
    """Forward эталона; возвращает (логиты, intermediate-словарь)."""
    intermediate = {}
    h = x
    for i in range(5):
        weight = params[f"conv{i}_w"].reshape(
            CONV_FILTERS[i], CONV_IN_CHANNELS[i], CONV_KERNEL[i], CONV_KERNEL[i]
        )
        bias = params[f"conv{i}_b"]
        h = F.conv2d(h, weight, bias, padding=CONV_PAD[i])
        h = F.relu(h)
        if CONV_POOL[i]:
            h = F.max_pool2d(h, 2)
        intermediate[f"fwd_stage{i}"] = h
    flat = intermediate["fwd_stage4"].flatten(1)
    lin1_w = params["lin1_w"].reshape(LIN1_OUT, FLATTEN_DIM)
    lin1 = flat @ lin1_w.T + params["lin1_b"]
    intermediate["fwd_lin1"] = lin1
    lin1n = F.relu(F.layer_norm(lin1, (LIN1_OUT,), params["ln_gamma"], params["ln_beta"], LN_EPS))
    intermediate["fwd_lin1n"] = lin1n
    lin2_w = params["lin2_w"].reshape(LIN2_OUT, LIN1_OUT)
    lin2 = F.relu(lin1n @ lin2_w.T + params["lin2_b"])
    intermediate["fwd_lin2"] = lin2
    lin3_w = params["lin3_w"].reshape(NUM_CLASSES, LIN2_OUT)
    logits = lin2 @ lin3_w.T + params["lin3_b"]
    intermediate["fwd_logits"] = logits
    return logits, intermediate


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Относительная погрешность: max|m-a| / max(1, max|m|)."""
    scale = max(1.0, expected.abs().max().item())
    return (actual - expected).abs().max().item() / scale


def compare_forward(dumps: dict, x: torch.Tensor, labels: torch.Tensor) -> bool:
    """Сравнивает активации эталона с DUMP-строками теста."""
    params = split_params(dumps)
    for name in params:
        params[name].requires_grad_(True)
    logits, intermediate = forward(params, x, labels)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    ok = True
    checks = [("fwd_x", x)] + [
        (tag, intermediate[tag])
        for tag in (
            "fwd_stage0",
            "fwd_stage1",
            "fwd_stage2",
            "fwd_stage3",
            "fwd_stage4",
            "fwd_lin1",
            "fwd_lin1n",
            "fwd_lin2",
            "fwd_logits",
        )
    ]
    for tag, expected in checks:
        actual = tensor(dumps[tag], *expected.shape)
        error = relative_error(actual, expected)
        status = "OK" if error <= FWD_TOL else "Расхождение"
        if error > FWD_TOL:
            ok = False
        print(f"{tag}: ошибка {error:.3e} ({status}, порог {FWD_TOL:.0e})")
    return compare_grads(dumps, params) and ok


def compare_grads(dumps: dict, params: dict) -> bool:
    """Сравнивает срезы градиентов сегментов с DUMP-строками теста."""
    ok = True
    linear_names = [
        "lin1_w",
        "lin1_b",
        "ln_gamma",
        "ln_beta",
        "lin2_w",
        "lin2_b",
        "lin3_w",
        "lin3_b",
    ]
    for seg in range(18):
        if seg < 10:
            param = params[f"conv{seg // 2}_{'w' if seg % 2 == 0 else 'b'}"]
        else:
            param = params[linear_names[seg - 10]]
        grad = param.grad.reshape(-1)
        indices = [int(value) for value in dumps[f"grad_idx{seg}"]]
        values = torch.tensor(dumps[f"grad_seg{seg}"], dtype=torch.float32)
        expected = grad[indices]
        error = relative_error(values, expected)
        status = "OK" if error <= GRAD_TOL else "Расхождение"
        if error > GRAD_TOL:
            ok = False
        print(f"grad_seg{seg}: ошибка {error:.3e} ({status}, порог {GRAD_TOL:.0e})")
    return ok


def main() -> int:
    dumps = load_dumps()
    missing = {"meta_sizes", "meta_labels", "w_params", "fwd_x", "fwd_logits"} - set(dumps)
    if missing:
        print(f"нет DUMP-тегов: {sorted(missing)}", file=sys.stderr)
        return 2
    x = tensor(dumps["fwd_x"], BATCH, 3, 32, 32)
    labels = torch.tensor([int(value) for value in dumps["meta_labels"]], dtype=torch.long)
    if compare_forward(dumps, x, labels):
        print("сверка сети с torch: PASSED")
        return 0
    print("сверка сети с torch: FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
