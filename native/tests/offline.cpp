#include "Sampler.h"
#include "adapter.h"
#include <thread>
#include <iostream>
#include <fstream>
#include <cmath>
#include <stdexcept>

using namespace studio;
void check(bool cond,const char* error) { if (!cond) throw std::runtime_error(error); }

static Hit tone(double freq) {
  std::vector<double> samples(rate);
  for (int i = origin; i < rate; ++i)
    samples[i] = 0.375 * std::cos(2 * 3.141592653589793 * freq * (i-origin) / rate);
  auto wav = wave24({samples});
  Json meta = {{"digest",waveDigest(wav)},{"settings",{{"instrument","kick"}}},
               {"model",manifest},{"meta",{{"rate",{{"origin",origin}}}}},
               {"proposal",{{"inputs",Json::object()}}}};
  tagWave(wav,meta);
  return Sound::restore(meta,std::move(wav));
}
static void checkAlignment() {
  Sampler sampler;
  sampler.previewVolume(1);
  Sampler::Trigger note{19,1};
  std::vector<float> l(1024),r(1024);
  for (int strike : {0,63,256,290,721,1842}) {
    std::vector<double> left(rate),right(rate);
    if (strike > 256) left[180] = -.001; // early filter ripple
    right[strike] = -.32;
    left[strike+27] = .73;
    auto hit = std::make_shared<Sound>();
    hit->wav = wave24({left,right});
    hit->pcm = decodeWave(hit->wav);
    check(hit->pcm.playbackStart == std::max(0,strike-8),"stereo onset");
    sampler.silence();
    sampler.select(hit);
    sampler.run(l.data(),r.data(),1024,&note,1);
    const int guard = std::min(8,strike);
    check(std::abs(r[19+guard]+.32)<1e-6 && std::abs(l[19+guard+27]-.73)<1e-6,"edit alignment");
    sampler.silence();
    sampler.preview(std::shared_ptr<const Audio>(hit,&hit->pcm),0);
    sampler.run(l.data(),r.data(),1024,nullptr,0);
    check(std::abs(r[guard]+.32)<1e-6,"preview alignment");
    check(hit->wav == wave24({left,right}),"playback mutated WAV");
  }
  std::vector<double> quiet(rate);
  quiet[76] = .001;
  quiet[438] = -.01;
  quiet[5000] = .98;
  check(decodeWave(wave24({quiet})).playbackStart == 68,"quiet leading attack");
  quiet.assign(rate,0);
  check(decodeWave(wave24({quiet})).playbackStart == origin-8,"silent fallback");
}
int main(int argc, char** argv) try {
  checkAlignment();
  auto a = tone(440.), b = tone(3000.);
  const Selection sel{a,{{"sound",{"bass"}},{"fine",Json::array()}}};
  auto data = pack(sel);
  auto copy = unpack(data.data(),data.size());
  check(copy.hit->pcm.left == a->pcm.left && copy.locks == sel.locks, "state");
  for (size_t n : {size_t(0),size_t(8),data.size()-1}) {
    bool rejected = false;
    try { unpack(data.data(),n); } catch (...) { rejected = true; }
    check(rejected,"truncation");
  }
  auto bad = data;
  bad[bad.size()/2] ^= 1;
  try { unpack(bad.data(),bad.size()); throw 0; } catch (const std::exception&) {}
  for (int i = 0; i < 100; ++i) {
    auto s = data.substr(24,i);
    check(fromBase64(toBase64(s),i) == s,"base64");
  }
  if (argc > 1) {
    std::ofstream(std::string(argv[1])+".state",std::ios::binary) << data;
    std::ofstream(std::string(argv[1])+".wav",std::ios::binary) << a->wav;
  }
  Sampler sampler;
  Sampler::Trigger trigger{71,0.5f};
  std::vector<float> l(96001),r(l.size());
  for (int sr : {44100,48000,96000}) {
    sampler.reset(sr);
    sampler.select(copy.hit);
    sampler.run(l.data(),r.data(),4000,&trigger,1);
    check(std::all_of(l.begin(),l.begin()+71,[](float x){return x==0;}),"early MIDI");
    check(l==r,"stereo");
    const double at = 71 + 8.*sr/rate;
    double err = 0;
    for (int i = 150; i < 3900; ++i) {
      double ref = 0.1875 * std::cos(2*3.141592653589793*440*(i-at)/sr);
      err = std::max(err,std::abs(l[i]-ref));
    }
    check(err < .00004,"pitch or onset drift");
    // Publishing B must not change an already ringing A.
    sampler.select(b);
    sampler.run(l.data(),r.data(),128,nullptr,0);
    check(std::abs(l[4]-0.1875*std::cos(2*3.141592653589793*440*(4004-at)/sr)) < .00004,"voice changed mid-hit");
    sampler.silence();
    sampler.run(l.data(),r.data(),128,nullptr,0);
    check(l[0]==0 && r[127]==0,"stop");
  }
  sampler.reset(rate);
  sampler.select(a);
  sampler.preview(std::shared_ptr<const Audio>(b,&b->pcm),origin);
  sampler.previewVolume(.5f);
  sampler.run(l.data(),r.data(),256,nullptr,0);
  check(l[0]==.1875f,"monitor");
  sampler.preview(nullptr,0);
  sampler.run(l.data(),r.data(),256,nullptr,0);
  check(l[255]==0,"stop monitor");
  std::thread swapper([&] {
    for (int i = 0; i < 25000; ++i) sampler.select(i&1 ? a : b);
  });
  trigger.offset = 0;
  for (int i = 0; i < 5000; ++i) sampler.run(l.data(),r.data(),64,&trigger,1);
  swapper.join();
  check(std::all_of(l.begin(),l.begin()+64,[](float x){return std::isfinite(x);}),"bad output");
  std::cout << "Passed offline project recall, corrupt state, MIDI timing, voice handover and preview.\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
