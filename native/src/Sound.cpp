#include "Sound.h"
#include "adapter.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace studio {
namespace {
void require(bool ok) {
  if (!ok) throw std::runtime_error("Incomplete or incompatible Drumform sound");
}
void put(std::string& dest, size_t value, int bytes = 4) {
  for (int i = 0; i < bytes; ++i) dest.push_back(char(value >> (i * 8)));
}
uint32_t get(const char* p, int bytes = 4) {
  uint32_t result = 0;
  for (int i = bytes - 1; i >= 0; --i) result = result * 256 + uint8_t(p[i]);
  return result;
}
void setLength(std::string& wav) {
  for (int i = 0; i < 4; ++i) wav[4 + i] = char((wav.size() - 8) >> (8 * i));
}
constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

// A render can have a little pre-ringing before the nominal 256-frame origin
// or start later. Look only near the strike, so a loud tail can't set the gate.
// Keep 8 frames of headroom and never trim through a sample above -42 dBFS.
int leadingSilence(const Audio& pcm) {
  const int end = std::min(pcm.size(),origin + rate * 40 / 1000);
  auto level = [&](int i){return std::max(std::abs(pcm.left[i]),std::abs(pcm.right[i]));};
  float peak = 0;
  for (int i = 0; i < end; ++i) peak = std::max(peak,level(i));
  const float threshold = std::clamp(peak * .0125f,.0003f,.008f);
  for (int i = 0; i < end; ++i)
    if (level(i) > threshold) return std::max(0,i-8);
  return origin-8;
}
} // namespace

Json parseBounded(const std::string& data) {
  return Json::parse(data, [](int depth, Json::parse_event_t, Json&) {
    if (depth > 32) throw std::runtime_error("Too many nested fields");
    return true;
  });
}

std::string wave24(const std::vector<std::vector<double>>& channels) {
  const size_t n = channels.size();
  require(n == 1 || n == 2);
  const size_t frames = channels[0].size(), bytes = frames * n * 3;
  require(frames >= 32768 && frames <= 13 * rate && channels.back().size() == frames);
  std::string wav("RIFF");
  wav.reserve(44 + bytes + 4096);
  put(wav, 0);
  wav += "WAVEfmt ";
  put(wav, 16);
  put(wav, 1, 2);
  put(wav, n, 2);
  put(wav, rate);
  put(wav, rate * n * 3);
  put(wav, n * 3, 2);
  put(wav, 24, 2);
  wav += "data";
  put(wav, bytes);
  for (size_t i = 0; i < frames; ++i) {
    for (const auto& c : channels) {
      require(std::abs(c[i]) <= 1.0);
      put(wav, uint32_t(int32_t(std::nearbyint(c[i] * 8388607.0))), 3);
    }
  }
  if (bytes & 1) wav.push_back(0);
  setLength(wav);
  return wav;
}
void tagWave(std::string& wav, const Json& preset) {
  auto data = preset.dump();
  require(data.size() < maxMetadata && wav.size() >= 44);
  wav += "DFRM";
  put(wav, data.size());
  wav += data;
  if (data.size() & 1) wav.push_back(0);
  setLength(wav);
}

// Only our own canonical PCM is accepted as native project data. Dropped WAVs
// are handled separately in Studio, where only their settings are imported.
Audio decodeWave(const std::string& wav) {
  auto p = wav.data();
  require(wav.size() >= 44 && wav.size() <= maxWave && !std::memcmp(p, "RIFF", 4)
          && get(p + 4) == wav.size() - 8 && !std::memcmp(p + 8, "WAVEfmt ", 8)
          && get(p + 16) == 16 && get(p + 20, 2) == 1 && get(p + 24) == rate
          && get(p + 34, 2) == 24 && !std::memcmp(p + 36, "data", 4));
  const unsigned n = get(p + 22, 2);
  const size_t bytes = get(p + 40);
  require((n == 1 || n == 2) && bytes % (3 * n) == 0 && 44 + bytes + (bytes & 1) <= wav.size());
  const size_t frames = bytes / (3 * n);
  require(frames >= 32768 && frames <= 13 * rate);
  const auto sample = [](const char* at) {
    auto value = get(at, 3);
    return (int(value ^ 8388608u) - 8388608) * (1.f / 8388608.f);
  };
  Audio pcm;
  pcm.left.resize(frames);
  pcm.right.resize(frames);
  p += 44;
  for (size_t i = 0; i < frames; ++i, p += 3 * n) {
    pcm.left[i] = sample(p);
    pcm.right[i] = n == 2 ? sample(p + 3) : pcm.left[i];
  }
  // Once per new or recalled WAV, after all synthesis, edits and transposition.
  pcm.playbackStart = leadingSilence(pcm);
  return pcm;
}
std::string waveDigest(const std::string& wav) {
  require(wav.size() >= 44);
  size_t bytes = get(wav.data() + 40);
  size_t end = 44 + bytes + (bytes & 1);
  require(end <= wav.size());
  auto raw = wav.substr(0, end);
  setLength(raw);
  return drumform::sha256(raw);
}

std::shared_ptr<Sound> Sound::restore(Json meta, std::string wav) {
  auto audio = decodeWave(wav);
  require(meta.at("digest") == waveDigest(wav) && meta.at("settings").is_object()
          && meta.at("meta").at("rate").at("origin") == origin
          && meta.at("proposal").at("inputs").is_object());
  size_t offset = 44 + get(wav.data() + 40);
  offset += offset & 1;
  require(offset + 8 <= wav.size() && !std::memcmp(wav.data() + offset, "DFRM", 4));
  size_t size = get(wav.data() + offset + 4);
  require(size <= maxMetadata && offset + 8 + size + (size & 1) == wav.size());
  auto preset = parseBounded(wav.substr(offset + 8, size));
  for (auto key : {"model", "settings", "digest"}) require(preset.at(key) == meta.at(key));
  return std::make_shared<Sound>(Sound{std::move(meta), std::move(wav), std::move(audio)});
}

std::string pack(const Selection& selection) {
  std::string state = "DFS1";
  if (!selection.hit) return state;
  const auto& sound = *selection.hit;
  const std::string header = Json{{"hit",sound.info}, {"locks",selection.locks}}.dump();
  require(header.size() <= maxMetadata && sound.wav.size() <= maxWave);
  put(state, header.size());
  state.append(header);
  state.append(sound.wav);
  return state;
}
Selection unpack(const char* bytes, size_t size) {
  require(size >= 4 && !std::memcmp(bytes,"DFS1",4));
  if (size == 4) return {};
  require(size >= 8 && size <= maxMetadata + maxWave + 8);
  size_t n = get(bytes + 4);
  require(n <= maxMetadata && 8 + n <= size);
  auto header = parseBounded(std::string(bytes + 8, n));
  require(header.at("locks").is_object());
  return {Sound::restore(std::move(header.at("hit")), std::string(bytes + 8 + n, size - 8 - n)), header.at("locks")};
}

std::string toBase64(const std::string& bytes) {
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  uint32_t v = 0;
  int bits = 0;
  for (unsigned char c : bytes) {
    bits += 8;
    v = v * 256 + c;
    while (bits >= 6) {
      bits -= 6;
      out += alphabet[(v >> bits) & 63];
    }
  }
  if (bits) out += alphabet[(v << (6 - bits)) & 63];
  while (out.size() % 4) out += '=';
  return out;
}
std::string fromBase64(const std::string& text, size_t maxBytes) {
  require(text.size() <= (maxBytes + 2) / 3 * 4 && text.size() % 4 == 0);
  static const auto inverse = [] {
    std::array<int, 256> a{};
    a.fill(-1);
    for (int i = 0; i < 64; ++i) a[uint8_t(alphabet[i])] = i;
    return a;
  }();
  std::string out;
  out.reserve(text.size() / 4 * 3);
  uint32_t v = 0;
  int bits = 0, pad = 0;
  for (unsigned char c : text) {
    if (c == '=') { require(++pad <= 2); continue; }
    require(!pad && inverse[c] >= 0);
    v = (v << 6) + inverse[c];
    bits += 6;
    if (bits >= 8) { bits -= 8; out += char(v >> bits); }
  }
  require(bits == pad * 2 && out.size() <= maxBytes);
  return out;
}
} // namespace studio
