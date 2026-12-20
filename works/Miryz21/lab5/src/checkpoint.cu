// Lab 5: чтение и запись чекпоинта (формат — checkpoint.cuh).

#include <fstream>

#include "checkpoint.cuh"

namespace {

// Читает ровно size байт из stream в buf; ложь — поток короче или ошибка.
bool ReadExact(std::ifstream &in, void *buf, std::size_t size) {
  in.read(static_cast<char *>(buf), static_cast<std::streamsize>(size));
  return in.gcount() == static_cast<std::streamsize>(size);
}

}  // namespace

int WriteCheckpoint(const std::string &path, const std::vector<float> &params) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return 1;
  }
  const std::uint32_t magic = checkpoint_magic;
  const std::uint32_t version = checkpoint_version;
  const std::uint64_t count = params.size();
  out.write(reinterpret_cast<const char *>(&magic), sizeof(magic));
  out.write(reinterpret_cast<const char *>(&version), sizeof(version));
  out.write(reinterpret_cast<const char *>(&count), sizeof(count));
  if (!params.empty()) {
    out.write(reinterpret_cast<const char *>(params.data()),
              static_cast<std::streamsize>(params.size() * sizeof(float)));
  }
  return out.good() ? 0 : 1;
}

int ReadCheckpoint(const std::string &path, std::size_t expected,
                   std::vector<float> *params) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return 2;
  }
  std::uint32_t magic = 0;
  std::uint32_t version = 0;
  std::uint64_t count = 0;
  if (!ReadExact(in, &magic, sizeof(magic)) ||
      !ReadExact(in, &version, sizeof(version)) ||
      !ReadExact(in, &count, sizeof(count))) {
    return 2;
  }
  if (magic != checkpoint_magic || version != checkpoint_version ||
      count != expected) {
    return 2;
  }
  params->assign(count, 0.0f);
  if (!ReadExact(in, params->data(),
                 static_cast<std::size_t>(count) * sizeof(float))) {
    return 2;
  }
  // После весов файл должен закончиться: лишие байты — повреждение.
  in.seekg(0, std::ios::end);
  const std::streamoff end = in.tellg();
  if (end != static_cast<std::streamoff>(checkpoint_header_size) +
                 static_cast<std::streamoff>(count) * sizeof(float)) {
    return 2;
  }
  return 0;
}