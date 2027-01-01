#pragma once
#include "Sound.h"
#include <atomic>
#include <array>
#include <algorithm>
#include <cmath>
#include <mutex>

namespace studio {
// The UI publishes immutable audio. The audio thread only borrows it. Even
// the final release of a long cymbal's storage happens off the audio thread.
class Sampler {
  static constexpr int polyphony = 12;
  static constexpr int taps = 24, phases = 512;
  struct Slot {
    std::atomic<int> users{0};
    std::shared_ptr<const Audio> audio;
    int start = 0;
  };
  struct Voice {
    Slot* slot = nullptr;
    double frame = 0;
    float gain = 1, release = 0;
    bool preview = false;
    void clear() noexcept {
      if (slot) slot->users.fetch_sub(1);
      slot = nullptr;
    }
  };
  std::array<Slot,polyphony + 4> slots_;
  std::array<Voice,polyphony> voices_;
  std::array<std::array<float,taps>,phases + 1> kernel_;
  double step_ = 1;
  float fade_ = 0;
  std::mutex publish_;
  std::atomic<int> active_{-1};
  std::atomic<uint64_t> audition_{0};
  std::atomic<float> previewGain_{0.65f};
  uint64_t consumed_ = 0;
  uint32_t sequence_ = 0;
  int place(std::shared_ptr<const Audio> audio, int start);
  void trigger(int index, float velocity, bool preview) noexcept;
  void begin() noexcept;
  float sample(const std::vector<float>& src, double frame) const noexcept;

 public:
  Sampler() { reset(44100); }
  // Non-audio side. May run concurrently with playback.
  void select(const Hit& hit);
  void preview(std::shared_ptr<const Audio> audio, int start);
  void previewVolume(float value) { previewGain_.store(std::clamp(value,0.f,1.f)); }
  // Host side. Reset only on changes of sample rate or transport reset.
  void reset(double sampleRate) noexcept;
  void silence() noexcept;
  struct Trigger { int offset; float velocity; }; // negative velocity = panic
  template<class Float>
  void run(Float* left, Float* right, int frames, const Trigger* events, int count,
           double gain = 1) noexcept {
    begin();
    const float monitor = previewGain_.load();
    int next = 0;
    for (int i = 0; i < frames; ++i) {
      while (next < count && events[next].offset <= i) {
        auto v = events[next++].velocity;
        if (v < 0) silence();
        else if (v > 0) trigger(active_.load(),v,false);
      }
      double l = 0, r = 0;
      for (auto& v : voices_) {
        if (!v.slot) continue;
        auto& audio = *v.slot->audio;
        float scale = v.gain * (v.preview ? monitor : 1.f);
        l += scale * sample(audio.left,v.frame);
        r += scale * sample(audio.right,v.frame);
        v.frame += step_;
        v.gain -= v.release;
        if (v.frame >= audio.size() || v.gain <= 0) v.clear();
      }
      if (left) left[i] = Float(l*gain);
      if (right) right[i] = Float(r*gain);
    }
  }
};
} // namespace studio
