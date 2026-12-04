// Подключение стороннего stb как системного заголовка.
//
// Сами тексты библиотеки лежат в файлах stb_image.header и
// stb_image_write.source: нестандартные расширения не попадают в проверки
// форматирования CI, а pragma system_header гасит diagnostics clang/clang-tidy
// по её коду.
#pragma once

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC system_header
#endif

#include "../third_party/stb_image.header"
#include "../third_party/stb_image_write.source"
