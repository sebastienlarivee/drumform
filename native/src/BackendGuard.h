#pragma once
#include <stdexcept>
#include <string>

namespace studio {
// Only a failed capability check triggers a retry. Invalid presets, cancellation
// and model errors must not cause a second render on the CPU.
struct UnsupportedOp : std::runtime_error {
  explicit UnsupportedOp(const std::string& op)
    : std::runtime_error("The graphics driver does not support " + op) {}
};
} // namespace studio
