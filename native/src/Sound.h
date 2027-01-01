#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <json.hpp>

namespace studio {
using Json = nlohmann::json;
constexpr int rate = 44100;
constexpr int origin = 256;
constexpr size_t maxWave = 13 * rate * 6 + 65536;
constexpr size_t maxMetadata = 65536;
constexpr const char* manifest = "57c3e82ecb3e56b44e0e6459d99020658a84e6e034ca24eb8b8c315e0c556045";

struct Audio {
  std::vector<float> left, right;
  int playbackStart = 0;
  int size() const { return int(left.size()); }
};

// PCM and recipe are kept together. The exact same PCM drives the instrument,
// preview, project recall and WAV export, even when the model is unavailable.
struct Sound {
  Json info;
  std::string wav;
  Audio pcm;

  std::string digest() const { return info.at("digest").get<std::string>(); }
  static std::shared_ptr<Sound> restore(Json meta, std::string wav);
};
using Hit = std::shared_ptr<const Sound>;
struct Selection {
  Hit hit;
  Json locks = Json::object();
};

std::string wave24(const std::vector<std::vector<double>>& channels);
void tagWave(std::string& wav, const Json& preset);
Audio decodeWave(const std::string& wav);
std::string waveDigest(const std::string& wav);
std::string pack(const Selection& selection);
Selection unpack(const char* bytes, size_t size);
Json parseBounded(const std::string& data);
std::string toBase64(const std::string& bytes);
std::string fromBase64(const std::string& text, size_t maxBytes);
} // namespace studio
