#pragma once
#include "Worker.h"

namespace studio {
bool exportFile(void* parent, const fs::path& folder, const std::string& op, const std::string& name, const std::string& bytes);
inline fs::path uniqueFile(const fs::path& folder, const std::string& name, const std::string& bytes) {
  fs::create_directories(folder);
  auto file = folder / fs::u8path(name);
  auto path = file;
  for (int i = 2; fs::exists(path); ++i) {
    if (i > 9999) throw std::runtime_error("Please tidy the drag folder");
    path = folder / (file.stem().string() + "-" + std::to_string(i) + file.extension().string());
  }
  writeFile(path,bytes);
  return path;
}
} // namespace studio
