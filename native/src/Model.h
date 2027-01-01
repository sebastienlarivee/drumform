#pragma once
#include "Sound.h"
#include <functional>

struct drumform_adapter;
namespace drumform { class Engine; }
namespace studio {

Json configuration();
class Model {
 public:
  Model(const std::string& file, const std::string& device = "", int threads = 0);
  ~Model();
  const std::string& backend() const;
  Json plan(const Json& settings, const drumform_adapter* kit = nullptr);
  Hit render(const Json& settings, const drumform_adapter* kit = nullptr,
             const std::function<bool()>& cancel = {});

 private:
  std::unique_ptr<drumform::Engine> engine_;
};
} // namespace studio
