#pragma once
#include "Sound.h"
namespace drumform {class Reader;}
namespace studio {
Json measure(const Audio& pcm, const drumform::Reader& reader, int kind);
}
