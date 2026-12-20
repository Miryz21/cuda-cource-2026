#!/usr/bin/env python3
"""Сверка собственных операций lab5 с torch: LayerNorm и softmax/CE.

Читает DUMP-строки из вывода tests/test_ops (собирается run_tests.sh),
пересчитывает forward и backward средствами torch с autograd и сравнивает
тензоры. Конфигурация фиксирована тестом: batch=4, n=16 (LN) и classes=10 (CE).

Коды выхода: 0 — совпадение; 1 — расхождение; 2 — ошибка запуска теста.
"""

import pathlib
import subprocess
import sys

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "test_ops"
BATCH = 4
TOL = 1e-4  # float32: иные порядки суммирования в редукциях


def load_dumps() -> dict:
    """Запускает тест и разбирает DUMP-строки в словари tag -> числа."""
    if not BIN.exists():
        print(f"нет бинарника {BIN}: соберите через tests/run_tests.sh", file=sys.stderr)
        sys.exit(2)
    result = subprocess.run([BIN], capture_output=True, text=True, check=False)
    dumps = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == "DUMP":
            dumps[parts[1]] = [float(value) for value in parts[2:]]
    missing = set(
        (
            "ln_x",
            "ln_gamma",
            "ln_beta",
            "ln_dy",
            "ln_eps",
            "ln_y",
            "ln_dx",
            "ln_dgamma",
            "ln_dbeta",
            "ce_logits",
            "ce_labels",
            "ce_row_loss",
            "ce_dlogits",
        )
    ) - set(dumps)
    if missing:
        print(f"нет DUMP-тегов: {sorted(missing)}", file=sys.stderr)
        sys.exit(2)
    return dumps


def tensor(values, *shape) -> torch.Tensor:
    """Список чисел в тензор заданной формы."""
    return torch.tensor(values, dtype=torch.float32).reshape(*shape)


def compare(name: str, got: torch.Tensor, expected: torch.Tensor) -> bool:
    """Печатает PASS/FAIL по максимальному абсолютному расхождению."""
    err = (got - expected).abs().max().item()
    ok = err <= TOL
    print(f"{'PASS' if ok else 'FAIL'}: {name} (max_err={err:.3e})")
    return ok


def main() -> int:
    dumps = load_dumps()
    n = 16
    x = tensor(dumps["ln_x"], BATCH, n)
    gamma = tensor(dumps["ln_gamma"], n)
    beta = tensor(dumps["ln_beta"], n)
    dy = tensor(dumps["ln_dy"], BATCH, n)
    eps = dumps["ln_eps"][0]

    y_ref = F.layer_norm(x, (n,), gamma, beta, eps)
    x_req = x.clone().requires_grad_(True)
    gamma_req = gamma.clone().requires_grad_(True)
    beta_req = beta.clone().requires_grad_(True)
    (F.layer_norm(x_req, (n,), gamma_req, beta_req, eps) * dy).sum().backward()

    classes = 10
    logits = tensor(dumps["ce_logits"], BATCH, classes)
    labels = torch.tensor(dumps["ce_labels"], dtype=torch.long)

    log_softmax = torch.logsumexp(logits, dim=1) - logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    logits_req = logits.clone().requires_grad_(True)
    F.cross_entropy(logits_req, labels).backward()

    ok = compare("LayerNorm forward", tensor(dumps["ln_y"], BATCH, n), y_ref)
    ok &= compare("LayerNorm dx", tensor(dumps["ln_dx"], BATCH, n), x_req.grad)
    ok &= compare("LayerNorm dgamma", tensor(dumps["ln_dgamma"], n), gamma_req.grad)
    ok &= compare("LayerNorm dbeta", tensor(dumps["ln_dbeta"], n), beta_req.grad)
    ok &= compare("CE построчный loss", tensor(dumps["ce_row_loss"], BATCH), log_softmax)
    ok &= compare("CE дlogits", tensor(dumps["ce_dlogits"], BATCH, classes), logits_req.grad)
    print("torch-сверка операций:", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
