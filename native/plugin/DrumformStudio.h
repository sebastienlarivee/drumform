#pragma once
#include "IPlug_include_in_plug_hdr.h"
#include "Session.h"

using namespace iplug;

class DrumformStudio final : public iplug::Plugin {
public:
  explicit DrumformStudio(const InstanceInfo& info);
  ~DrumformStudio() override;
  void ProcessBlock(sample**, sample**, int) override;
  void ProcessMidiMsg(const IMidiMsg&) override;
  void OnReset() override;
  bool SerializeState(IByteChunk&) const override;
  int UnserializeState(const IByteChunk&, int) override;
  void OnIdle() override;
  void OnMessageFromWebView(const char*) override;
  void OnWebContentLoaded() override;
  bool OnCanNavigateToURL(const char* url) override;
  void* OpenWindow(void*) override;
  void CloseWindow() override;
  void OnParentWindowResize(int width, int height) override;
#ifdef VST3_API
  Steinberg::IPlugView* PLUGIN_API createView(const char* name) override;
#endif
private:
  void openEditor();
  void select(studio::Selection);
  void initialSize();
  void requestSize(const std::string& action, int dx, int dy);
  void applySize();
  bool sized_ = false, resized_ = false;
  int startWidth_ = 0, startHeight_ = 0;
  int nextWidth_ = 0, nextHeight_ = 0;
  void* parent_ = nullptr;
  std::shared_ptr<studio::Worker> worker_;
  std::shared_ptr<studio::Session> editor_;
  studio::Library history_;
  studio::Sampler sampler_;
  std::array<studio::Sampler::Trigger,512> triggers_;
  int nTriggers_ = 0;
  mutable std::mutex stateMutex_;
  studio::Selection current_;
  std::atomic<bool> restored_{false};
  bool loading_ = false;
  bool startDocument_ = false;
};
