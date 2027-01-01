#include "Model.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;
using namespace studio;

static void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

int main(int argc, char** argv) try {
  if (argc < 3) throw std::runtime_error("studio-model <GGUF> <output directory> [device] [quick]");
  const auto directory = fs::u8path(argv[2]);
  fs::create_directories(directory);
  const bool quick = argc >= 5;
  auto config = configuration();
  const auto start = std::chrono::steady_clock::now();
  Model model(argv[1], argc > 3 ? argv[3] : "", 4);
  std::cout << model.backend() << " load "
            << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count() << " s\n";
  auto render = [&](std::string name, const Json& input) {
    auto planned = model.plan(input).at("proposal");
    auto hit = model.render(input);
    auto& meta = hit->info;
    check(meta.at("proposal") == planned, "Plan mismatch");
    check(hit->digest() == waveDigest(hit->wav), "Digest mismatch");
    auto recipe = meta.at("settings");
    check(model.plan(recipe).at("proposal") == planned, "Recalled proposal mismatch");
    Selection saved{hit, {{"sound", {"bass"}}, {"fine", {"attack"}}}};
    std::string state = pack(saved);
    auto restored = unpack(state.data(),state.size());
    check(restored.locks == saved.locks && restored.hit->info == meta &&
          restored.hit->pcm.left == hit->pcm.left && restored.hit->pcm.right == hit->pcm.right &&
          restored.hit->wav == hit->wav &&
          restored.hit->pcm.playbackStart == hit->pcm.playbackStart, "Recall mismatch");
    check(fromBase64(toBase64(state),state.size()) == state, "Message transport mismatch");
    std::cout << name << " " << meta.at("seconds") << " s, " << hit->pcm.size() << " frames" << std::endl;
    std::ofstream(directory / (name + ".wav"),std::ios::binary) << hit->wav;
    std::ofstream(directory / (name + ".state"),std::ios::binary) << state;
    std::ofstream(directory / (name + ".json")) << meta.dump(2);
    return hit;
  };
  auto kick = config["start"]["kick"];
  auto first = render("kick", kick);
  auto s = first->info.at("settings");
  s["tone"] = {{"air",4.0}};
  auto fine = render("fine",s);
  check(fine->digest() != first->digest(), "No edit");
  s["timing"]["decay"] = -34;
  render("timing",s);
  s["semitones"] = -2.;
  s["keep_envelope"] = true;
  render("tune",s);
  check(render("reset",kick)->digest() == first->digest(), "Seed drift");
  if (quick) return 0;
  for (auto kind : {"snare","clap","hat","cymbal","perc"}) render(kind,config["start"][kind]);
  s = first->info.at("settings");
  s["prompt"] = "pillowy not clicky";
  s["frozen"] = first->info.at("proposal").at("inputs");
  auto frozen = render("freeze",s);
  check(frozen->info.at("proposal").at("inputs") == s["frozen"], "Lost locks");
  s["knobs"]["bass"] = 1.75;
  s["pin"] = first->info.at("meta").at("landmarks");
  s["tone"]["air"] = -3;
  render("pin",s);
  s = config["start"]["perc"];
  s["width"] = 0;
  s["prompt"] = "café bell";
  render("mono",s);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << std::endl;
  return 1;
}
