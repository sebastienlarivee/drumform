#include "Sampler.h"
#include <stdexcept>

namespace studio {
static_assert(std::atomic<int>::is_always_lock_free && std::atomic<uint64_t>::is_always_lock_free);
int Sampler::place(std::shared_ptr<const Audio> audio, int start) {
  if (!audio || audio->size() < 1) return -1;
  int found = -1;
  const int previous = int(audition_.load() & 255u) - 1;
  for (size_t i = 0; i < slots_.size(); ++i) {
    if (int(i) == previous || int(i) == active_.load()) continue;
    auto& slot = slots_[i];
    int free = 0;
    if (!slot.users.compare_exchange_strong(free, -1)) continue;
    if (found < 0) {
      slot.start = std::clamp(start,0,audio->size()-1);
      slot.audio = std::move(audio);
      found = int(i);
    } else slot.audio.reset();
    slot.users.store(0);
  }
  return found;
}

void Sampler::select(const Hit& hit) {
  std::lock_guard<std::mutex> guard(publish_);
  if (!hit) { active_.store(-1); return; }
  const auto& pcm = hit->pcm;
  active_.store(place(std::shared_ptr<const Audio>(hit,&pcm),pcm.playbackStart));
}
void Sampler::preview(std::shared_ptr<const Audio> audio, int start) {
  std::lock_guard<std::mutex> guard(publish_);
  if (audio && !start) start = audio->playbackStart;
  auto index = place(std::move(audio),start);
  audition_.store((uint64_t(++sequence_) << 8) | unsigned(index + 1));
}
void Sampler::begin() noexcept {
  auto cmd = audition_.load();
  if (cmd == consumed_) return;
  consumed_ = cmd;
  for (auto& v : voices_) if (v.slot && v.preview && !v.release) v.release = v.gain * fade_;
  trigger(int(cmd & 255u)-1,1.f,true);
}

void Sampler::trigger(int index, float velocity, bool preview) noexcept {
  if (index < 0) return;
  Slot& slot = slots_[index];
  int users = slot.users.load();
  if (users < 0 || !slot.users.compare_exchange_strong(users,users+1)) return;
  // The publisher can retire a slot while we take a reference. Until users is
  // zero the storage will remain alive, even for voices from the previous hit.
  if ((preview ? consumed_ != audition_.load() : active_.load() != index) || !slot.audio) {
    slot.users.fetch_sub(1);
    return;
  }
  Voice* take = &voices_[0];
  for (auto& voice : voices_) {
    if (!voice.slot) { take = &voice; break; }
    if (voice.frame > take->frame) take = &voice;
  }
  take->clear();
  *take = Voice{&slot, double(slot.start), velocity, 0.f, preview};
}
void Sampler::silence() noexcept {
  for (auto& voice : voices_) voice.clear();
}

void Sampler::reset(double sampleRate) noexcept {
  silence();
  if (!std::isfinite(sampleRate) || sampleRate < 8000) sampleRate = rate;
  step_ = rate / sampleRate;
  fade_ = float(1.0 / (sampleRate * 0.005));
  consumed_ = audition_.load();
  // Fractional-delay bank for non-44.1 kHz sessions, built outside run().
  constexpr double pi = 3.141592653589793;
  const double cutoff = std::min(1., 1. / step_);
  for (int p = 0; p <= phases; ++p) {
    auto& row = kernel_[p];
    double sum = 0;
    for (int i = 0; i < taps; ++i) {
      const double x = i - (taps/2 - 1) - double(p)/phases;
      const double sinc = x == 0 ? cutoff : std::sin(pi*cutoff*x)/(pi*x);
      const double window = 0.42 + 0.50*std::cos(2*pi*x/taps) + 0.08*std::cos(4*pi*x/taps);
      row[i] = float(sinc * window);
      sum += row[i];
    }
    for (auto& v : row) v = float(v/sum);
  }
}
float Sampler::sample(const std::vector<float>& src, double frame) const noexcept {
  const int whole = int(frame);
  if (step_ == 1) return src[whole];
  const int start = whole - (taps/2 - 1);
  const auto& filter = kernel_[int((frame - whole)*phases + .5)];
  float value = 0;
  for (int i = std::max(0,-start); i < std::min(taps,int(src.size())-start); ++i)
    value += filter[i] * src[start+i];
  return value;
}
} // namespace studio
