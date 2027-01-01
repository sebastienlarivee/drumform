// See the public Python engine's controls.analyze and engine.measure.
// Read the exported PCM, including any tuning and final edits.
#include "Measure.h"
#include "dsp.h"
#include "prompt.h"
#include <numeric>

namespace studio {
Json measure(const Audio& pcm, const drumform::Reader& reader, int kind) {
  using namespace drumform;
  const auto k = Instrument(kind);
  Vec mid(N), cumulative(N);
  double side = 0, energy = 0, total = 0;
  for (int i = 0; i < pcm.size(); ++i) {
    const double l = pcm.left[i], r = pcm.right[i];
    side += sq(l - r);
    energy += sq(l) + sq(r);
    if (i < N) {
      mid[i] = float((l + r) * 0.5);
      cumulative[i] = (total += 2 * sq(mid[i]));
    }
  }
  total = std::max(total, 1e-18);
  Json result;
  const double fractions[] = {.10, .50, .95};
  for (int i = 0; i < 3; ++i) {
    auto ix = std::lower_bound(cumulative.begin(), cumulative.end(), fractions[i] * total);
    result[CONTROL_NAMES[i]] = std::max(1., (ix - cumulative.begin() - PREROLL) / 44.1);
  }
  result["width"] = side / std::max(2 * energy, 1e-12);
  auto db = [](double x) { return 10 * std::log10(std::max(1e-14, x)); };
  auto z = [&](int i, double x) {
    result[CONTROL_NAMES[i]] = (x - reader.center(k, i)) / reader.scale(k, i);
  };
  // v1 calibrates crest to two seconds even though it analyses the 32k prefix.
  z(CREST, db(sq(peak(mid)) / (total / (FRAMES * 2))));
  Vec pool(442), w(882), frame(882);
  for (int i = 0; i < 882; ++i) w[i] = 0.5 - 0.5 * std::cos(2 * PI * i / 882);
  for (int m = 0; m < 100; ++m) {
    const int start = int(std::nearbyint(220.5 * m)) - 441;
    for (int i = 0; i < 882; ++i) frame[i] = start + i >= 0 ? mid[start + i] * w[i] : 0;
    auto bins = rfft(frame);
    for (int i = 0; i < 442; ++i) pool[i] += 2 * std::norm(bins[i]);
  }
  auto sum = [&](int a, int b) { return std::accumulate(pool.begin()+a, pool.begin()+b, 0.0); };
  auto peaks = [&](int a, int b) {
    double value = 0;
    for (int i = a; i < b; i += 20)
      value += *std::max_element(pool.begin() + i, pool.begin() + i + 20);
    return std::log2(std::max(1., 100 * value / std::max(1e-12, sum(a, b))));
  };
  const double epsilon = std::max(sum(0,442)*1e-7, 1e-18);
  const double a = sum(0,4)+epsilon, b = sum(4,20)+epsilon, c = sum(20,40)+epsilon;
  const double d = sum(40,160)+epsilon, e = sum(160,320)+epsilon;
  z(BASS, db(a/(b+c+d+e)));
  z(LOW_MID, db(b/(c+d)));
  z(UPPER_MID, db(d/(b+c)));
  z(AIR, db(e/d));
  z(RING, peaks(160,320));
  z(RESONANCE, peaks(20,160));
  const auto bins = rfft(mid.data(), 8192, 8192);
  int peakBin = 6;
  for (int i = 7; i < 279; ++i)
    if (std::norm(bins[i]) > std::norm(bins[peakBin])) peakBin = i;
  result["pitch"] = double(peakBin * RATE) / 8192;
  return result;
}
} // namespace studio
