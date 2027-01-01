#include "Model.h"
#include "Measure.h"
#include "adapter.h"
#include "engine.h"
#include <chrono>
#include <stdexcept>
#if defined(_M_X64)
#include <immintrin.h>
#endif

namespace studio {
namespace {
using namespace drumform;
constexpr const char* times[] = {"attack","body","decay"};
constexpr const char* tones[] = {"bass","low_mid","upper_mid","air"};
constexpr const char* details[] = {"plain","micro","needle","bridge","filament","lens"};
constexpr const char* tails[] = {"fixed","natural","motion"};
const Json modes = {
  {"kick", {"micro","plain","needle"}}, {"snare", {"needle","plain","micro"}},
  {"clap", {"needle","plain","micro"}}, {"hat", {"bridge","filament","lens","plain"}},
  {"cymbal", {"filament","bridge","lens","plain"}}, {"perc", {"needle","plain"}}
};

template<size_t N>
int indexOf(const char* const (&names)[N], const std::string& name) {
  for (size_t i = 0; i < N; ++i) if (name == names[i]) return int(i);
  throw std::runtime_error("Unrecognized instrument, control or mode");
}
int64_t seedValue(const Json& value) {
  if (!value.is_number_integer() || value < 0 || value > 2147483647)
    throw std::invalid_argument("Use a whole seed from 0 to 2147483647");
  return value.get<int64_t>();
}
bool present(const Json& value, const char* key) {
  return value.contains(key) && !value.at(key).is_null();
}

// Keep the prompt storage alive for the entire synchronous engine call.
struct Input {
  drumform_request r{};
  std::string text;
  Input(const Json& s, const drumform_adapter* kit) {
    auto kind = indexOf(CLASSES, s.at("instrument").get<std::string>());
    drumform_defaults(&r, kind);
    text = s.value("prompt","");
    for (unsigned char c : text) if (c < 32) throw std::runtime_error("Use a single line of text");
    if (present(s, "shapeSeed") || s.value("linked", false) || s.value("engine","v1") != "v1")
      throw std::runtime_error("Select a Drumform v1 preset");
    r.prompt = text.c_str();
    r.seed = uint32_t(seedValue(s.at("seed")));
    r.style_seed = present(s,"styleSeed") ? seedValue(s.at("styleSeed")) : -1;
    r.amount = s.value("amount", r.amount);
    r.suggest = s.value("suggest", r.suggest);
    r.width = s.value("width", r.width);
    r.hz = present(s,"hz") ? s.at("hz").get<double>() : 0;
    r.semitones = s.value("semitones", 0.);
    r.keep_envelope = s.value("keep_envelope", false);
    r.dips = s.value("dips", true);
    if (present(s,"detail")) r.detail = indexOf(details, s.at("detail").get<std::string>());
    if (present(s,"tail")) r.tail = indexOf(tails, s.at("tail").get<std::string>());
    if (present(s,"knobs")) {
      for (auto& it : s.at("knobs").items()) {
        int i = indexOf(CONTROL_NAMES, it.key());
        r.held |= (1u << i);
        r.knobs[i] = it.value().get<float>();
      }
    }
    r.frozen = present(s,"frozen");
    if (r.frozen)
      for (int i = 0; i < CONTROLS; ++i)
        if (i != WIDTH) r.base[i] = s.at("frozen").at(CONTROL_NAMES[i]).get<float>();
    if (present(s,"timing")) for (auto& it : s.at("timing").items())
      r.timing[indexOf(times,it.key())] = it.value().get<double>();
    if (present(s,"tone")) for (auto& it : s.at("tone").items())
      r.tone[indexOf(tones,it.key())] = it.value().get<double>();
    r.pinned = present(s,"pin");
    if (r.pinned) {
      for (int i = 0; i < 3; ++i) r.pin_times[i] = s.at("pin").at("times").at(times[i]).get<double>();
      for (int i = 0; i < 4; ++i) r.pin_levels[i] = s.at("pin").at("levels").at(tones[i]).get<double>();
    }
    r.adapter = kit;
    validate(r);
  }

  // drumform.cpp's public API doesn't expose plan-only requests yet.
  Request prompt() const {
    Request q;
    q.instrument = Instrument(r.instrument);
    q.prompt = text;
    q.seed = r.seed;
    q.amount = r.amount;
    q.suggest = r.suggest;
    q.hz = r.hz;
    q.frozen = r.frozen != 0;
    for (int i = 0; i < CONTROLS; ++i) {
      q.held[i] = (r.held >> i) & 1;
      q.knobs[i] = r.knobs[i];
      q.base[i] = r.base[i];
    }
    return q;
  }
};

Json describe(const Reader& reader, const Input& in, const Plan& plan) {
  auto k = Instrument(in.r.instrument);
  Json proposal;
  for (int i = 0; i < CONTROLS; ++i) {
    if (i == WIDTH) continue;
    auto name = CONTROL_NAMES[i];
    proposal["inputs"][name] = plan.z[i];
    proposal["base"][name] = plan.proposal[i];
    auto c = reader.center(k, i), s = reader.scale(k, i);
    if (i < 3)
      proposal["measures"][name] = {c,s,std::max(-3.,(1e-5-c)/s),std::min(3.,(Times::last()-1e-5-c)/s)};
    if (i == PITCH) proposal["peak"] = {c,s};
  }
  Json cues = Json::array();
  for (const auto& name : plan.cues) cues.push_back({{"name",name}});
  return {{"proposal",proposal},{"interpretation",{
    {"cues",cues},{"unmatched",plan.unmatched},{"notes",plan.notes}
  }}};
}
} // namespace

Json configuration() {
  Json config = {{"service","drumform-studio-v1"},{"model",manifest},{"version","1.0.0"},
                 {"rate",rate},{"details",modes},{"kits",Json::array()}};
  for (int k = 0; k < DRUMFORM_INSTRUMENTS; ++k) {
    drumform_request r;
    drumform_starter(&r, k);
    const auto kind = drumform_instrument_name(k);
    config["widths"][kind] = r.width;
    config["start"][kind] = {{"instrument",kind},{"seed",r.seed},{"prompt",r.prompt},{"suggest",r.suggest}};
  }
  return config;
}

Model::Model(const std::string& file, const std::string& device, int threads) {
  engine_ = std::make_unique<drumform::Engine>(file,device,threads);
  if (engine_->nets.digest() != manifest) throw std::runtime_error("Select the Drumform v1 model");
}
Model::~Model() = default;
const std::string& Model::backend() const { return engine_->nets.backend(); }

Json Model::plan(const Json& settings, const drumform_adapter* kit) {
  Input in(settings,kit);
  auto& reader = engine_->reader;
  return describe(reader,in,reader.plan(in.prompt()));
}

Hit Model::render(const Json& settings, const drumform_adapter* kit, const std::function<bool()>& cancel) {
#if defined(_M_X64)
  // Long filter tails otherwise spend most of a live edit on subnormal values.
  // This scope runs on the render worker. Preserve the caller's FP settings.
  struct FloatMode {
    const unsigned saved = _mm_getcsr();
    FloatMode() { _mm_setcsr(saved | _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON); }
    ~FloatMode() { _mm_setcsr(saved); }
  } mode;
#endif
  const auto start = std::chrono::steady_clock::now();
  Input in(settings,kit);
  engine_->nets.cancelled = cancel;
  struct Reset {
    drumform::Nets& nets;
    ~Reset() { nets.cancelled = nullptr; }
  } reset{engine_->nets};
  auto generated = engine_->render(in.r);
  if (cancel && cancel()) throw std::runtime_error("Cancelled");
  auto model = engine_->nets.digest();
  if (kit) model += "+" + kit->id;
  auto preset = parseBounded(drumform::preset_json(in.r,generated.plan,model));
  auto& normalized = preset["settings"];
  normalized["shapeSeed"] = nullptr;
  normalized["linked"] = false;
  normalized["engine"] = "v1";
  auto sound = std::make_shared<Sound>();
  sound->wav = wave24(generated.audio);
  sound->pcm = decodeWave(sound->wav);
  auto& info = sound->info;
  info = describe(engine_->reader,in,generated.plan);
  info["model"] = model;
  info["device"] = engine_->nets.backend().rfind("CPU",0) == 0 ? "cpu" :
                   engine_->nets.backend().rfind("Vulkan",0) == 0 ? "vulkan" : "metal";
  info["settings"] = normalized;
  info["measured"] = measure(sound->pcm,engine_->reader,in.r.instrument);
  info["digest"] = preset["digest"] = drumform::sha256(sound->wav);
  tagWave(sound->wav,preset);
  Json landmarks;
  for (int i = 0; i < 3; ++i) landmarks["times"][times[i]] = generated.times[i];
  for (int i = 0; i < 4; ++i) landmarks["levels"][tones[i]] = generated.levels[i];
  info["meta"] = {{"channels",generated.audio.size()},{"landmarks",landmarks},
                  {"rate",{{"origin",origin}}},{"limited",generated.limited}};
  info["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  return sound;
}
} // namespace studio
