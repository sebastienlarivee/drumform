#pragma once
#include <cstdio>
#include <cstdlib>

namespace studio {
// Opt-in troubleshooting on UI and worker threads. Never log audio, settings,
// text, filenames or anything in the realtime path.
inline void trace(const char* event) {
#ifdef _MSC_VER
  static const bool enabled = []{
    size_t size = 0;
    return getenv_s(&size,nullptr,0,"DRUMFORM_STUDIO_TRACE") == 0 && size > 1;
  }();
#else
  static const bool enabled = std::getenv("DRUMFORM_STUDIO_TRACE") != nullptr;
#endif
  if (enabled) {
    std::fprintf(stderr, "Drumform: %s\n",event);
    std::fflush(stderr);
  }
}
}
