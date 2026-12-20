#!/usr/bin/env python3
"""Кросс-чек net.cu с библиотечным эталоном torch (lab4.md, строка 27):
forward, loss, градиенты и веса после одного шага SGD при одинаковых входах
и начальных весах. Входы и результаты GPU берутся из DUMP-строк вывода
test_net (бинарник собирает tests/run_tests.sh); torch работает на CPU во
float32 — та же модель точности, GPU не требуется. Дополнительно проверяется
строка 27: хотя бы один ненулевой градиент скрытого слоя.

Запуск (из works/Miryz21/lab4; python с установленным torch):
  python tests/test_torch_ref.py [путь к build/test_net]
"""

import subprocess
import sys

import torch

TORCH_TOL = 1e-4  # float32: иные порядки суммирования и tanh-реализации

# Теги дампа, без которых сверка невозможна.
REQUIRED = ("x", "y", "params", "pred", "loss", "grads", "params_after", "lr")


def load_dumps(binary: str) -> dict:
    """Запустить test_net и собрать строки 'DUMP <tag> v0 v1 ...'."""
    result = subprocess.run([binary], capture_output=True, text=True, check=True)
    dumps = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == "DUMP":
            dumps[parts[1]] = [float(value) for value in parts[2:]]
    return dumps


def main() -> int:
    binary = sys.argv[1] if len(sys.argv) > 1 else "build/test_net"
    dumps = load_dumps(binary)
    missing = [tag for tag in REQUIRED if tag not in dumps]
    if missing:
        print(f"FAIL: в выводе {binary} нет DUMP-строк: {missing}")
        return 1

    torch.set_default_dtype(torch.float32)
    x = torch.tensor(dumps["x"])
    y = torch.tensor(dumps["y"])
    # Сегменты параметров в том же порядке, что в SgdKernel:
    # w1[16], b1[16], w2[16], b2[1]. Input dim = 1, поэтому w1 — вектор (16,).
    w1 = torch.tensor(dumps["params"][0:16], requires_grad=True)
    b1 = torch.tensor(dumps["params"][16:32], requires_grad=True)
    w2 = torch.tensor(dumps["params"][32:48], requires_grad=True)
    b2 = torch.tensor(dumps["params"][48:49], requires_grad=True)
    lr = dumps["lr"][0]

    # Эталонный forward: pre = x*w1 + b1; h = tanh(pre); pred = h*w2 + b2.
    pre = x[:, None] * w1[None, :] + b1[None, :]
    h = torch.tanh(pre)
    pred = (h * w2[None, :]).sum(dim=1) + b2
    # Средняя MSE — та же функция потерь, что и в net.cu (строка 19 задания).
    loss = ((pred - y) ** 2).mean()
    loss.backward()

    # Один шаг SGD — та же формула, что в SgdKernel: w -= lr * gw.
    with torch.no_grad():
        params_after = torch.cat(
            [w1 - lr * w1.grad, b1 - lr * b1.grad, w2 - lr * w2.grad, b2 - lr * b2.grad]
        )

    checks = [
        ("forward (pred)", torch.tensor(dumps["pred"]), pred.detach()),
        ("loss", torch.tensor([dumps["loss"][0]]), loss.detach().reshape(1)),
        (
            "градиенты (49)",
            torch.tensor(dumps["grads"]),
            torch.cat([w1.grad, b1.grad, w2.grad, b2.grad]),
        ),
        ("веса после шага", torch.tensor(dumps["params_after"]), params_after),
    ]
    failures = 0
    for name, gpu, ref in checks:
        err = (gpu - ref).abs().max().item()
        ok = err <= TORCH_TOL
        failures += int(not ok)
        print(f"{name:<22} max_err={err:.3e}  tol={TORCH_TOL:.0e}  {'PASS' if ok else 'FAIL'}")

    # Строка 27: хотя бы один ненулевой градиент скрытого слоя (GPU и эталон).
    gw1_gpu = torch.tensor(dumps["grads"][0:16]).abs().max().item()
    gw1_ref = w1.grad.abs().max().item()
    ok = gw1_gpu > 0.0 and gw1_ref > 0.0
    failures += int(not ok)
    print(
        f"{'ненулевой градиент скрытого':<22} max|gw1|: gpu={gw1_gpu:.3e} "
        f"torch={gw1_ref:.3e}  {'PASS' if ok else 'FAIL'}"
    )

    print("\nВСЕ ТЕСТЫ PASSED" if failures == 0 else f"\nЕСТЬ FAIL: {failures}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
