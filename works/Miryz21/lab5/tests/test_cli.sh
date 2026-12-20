#!/usr/bin/env bash
# Lab 5: тесты контракта CLI — коды 0/1/2, конфликты путей, формат входа.
set -u
cd "$(dirname "$0")/.." || exit 1
BIN=build/submission
if [[ ! -x $BIN ]]; then
  echo "нет сборки: cmake --build build --target submission"
  exit 1
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

pass=0
fail=0
# check <имя> <ожидаемый код> <фактический код>
check() {
  if [[ "$2" == "$3" ]]; then
    pass=$((pass + 1))
    echo "PASS: $1"
  else
    fail=$((fail + 1))
    echo "FAIL: $1 (ожидалось $2, получено $3)"
  fi
}

# Фикстуры бинарного формата: валидная, пустая, усечённая, с метками вне
# диапазона; каталог withckpt — вход (настоящий чекпоинт создаст train ниже),
# badckpt — вход плюс заведомо испорченный чекпоинт.
python3 - "$TMP" <<'EOF'
import os
import sys

tmp = sys.argv[1]


def record(coarse, fine):
    return bytes([coarse, fine]) + bytes(3072)


with open(os.path.join(tmp, "good.bin"), "wb") as f:
    for i in range(3):
        f.write(record(i % 20, i))
open(os.path.join(tmp, "empty.bin"), "wb").close()
with open(os.path.join(tmp, "trunc.bin"), "wb") as f:
    f.write(record(0, 0)[:-5])
with open(os.path.join(tmp, "badfine.bin"), "wb") as f:
    f.write(record(0, 100))
with open(os.path.join(tmp, "badcoarse.bin"), "wb") as f:
    f.write(record(20, 0))
os.mkdir(os.path.join(tmp, "withckpt"))
with open(os.path.join(tmp, "withckpt", "data.bin"), "wb") as f:
    f.write(record(1, 2))
os.mkdir(os.path.join(tmp, "badckpt"))
with open(os.path.join(tmp, "badckpt", "data.bin"), "wb") as f:
    f.write(record(1, 2))
with open(os.path.join(tmp, "badckpt", "model.ckpt"), "wb") as f:
    f.write(b"not a checkpoint")
EOF

run() {
  "$BIN" "$@" > /dev/null 2>&1
  echo $?
}

# Настоящий чекпоинт для каталога withckpt (обучение на одном примере).
check "train одного примера 0" 0 \
  "$(run --mode train --input "$TMP/withckpt/data.bin" \
     --output "$TMP/withckpt/model.ckpt")"

check "help возвращает 0" 0 "$(run --help)"
check "без аргументов 2" 2 "$(run)"
check "неизвестный флаг 2" 2 "$(run --input "$TMP/good.bin" --output "$TMP/o.txt" --wat)"
check "неверный режим 2" 2 "$(run --mode nope --input "$TMP/good.bin" --output "$TMP/o.txt")"
check "нет входа 2" 2 "$(run --output "$TMP/o.txt")"
check "пустой вход 2" 2 "$(run --input "$TMP/empty.bin" --output "$TMP/o.txt")"
check "усечённый вход 2" 2 "$(run --input "$TMP/trunc.bin" --output "$TMP/o.txt")"
check "fine-метка вне диапазона 2" 2 "$(run --input "$TMP/badfine.bin" --output "$TMP/o.txt")"
check "coarse-метка вне диапазона 2" 2 "$(run --input "$TMP/badcoarse.bin" --output "$TMP/o.txt")"
check "errors-out в train 2" 2 \
  "$(run --mode train --augment --errors-out "$TMP/e.txt" \
     --input "$TMP/good.bin" --output "$TMP/o.ckpt")"
check "augment в eval 2" 2 "$(run --augment --input "$TMP/good.bin" --output "$TMP/o.txt")"
check "output=input в train 1" 1 \
  "$(run --mode train --input "$TMP/good.bin" --output "$TMP/good.bin")"
check "output=input в eval 1" 1 "$(run --input "$TMP/good.bin" --output "$TMP/good.bin")"
check "output=чекпоинт 1" 1 \
  "$(run --input "$TMP/withckpt/data.bin" --output "$TMP/withckpt/model.ckpt")"
check "errors-out=output 1" 1 \
  "$(run --input "$TMP/withckpt/data.bin" --output "$TMP/p.txt" \
     --errors-out "$TMP/p.txt")"
ln -sf "$TMP/good.bin" "$TMP/link.bin"
check "output через ссылку 1" 1 "$(run --input "$TMP/good.bin" --output "$TMP/link.bin")"
check "eval без чекпоинта 2" 2 "$(run --input "$TMP/good.bin" --output "$TMP/p.txt")"
check "битый чекпоинт 2" 2 \
  "$(run --input "$TMP/badckpt/data.bin" --output "$TMP/p.txt")"

# Валидные вызовы после реализации: обучение и предсказания проходят (код 0).
check "валидный eval 0" 0 \
  "$(run --input "$TMP/withckpt/data.bin" --output "$TMP/p.txt")"
check "валидный train 0" 0 \
  "$(run --mode train --input "$TMP/good.bin" --output "$TMP/o.ckpt")"

echo "тесты: $pass пройдено, $fail провалено"
[[ $fail -eq 0 ]]