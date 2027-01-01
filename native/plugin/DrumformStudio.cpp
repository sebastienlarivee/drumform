#include "DrumformStudio.h"
#include "IPlug_include_in_plug_src.h"
#include "Export.h"
#include "Trace.h"

namespace studio { const std::string& document(); }
#ifdef APP_API
static constexpr bool standalone = true;
#else
static constexpr bool standalone = false;
#endif

DrumformStudio::DrumformStudio(const InstanceInfo& info)
: iplug::Plugin(info,MakeConfig(1,1)), history_(standalone) {
  studio::trace("created");
  GetParam(0)->InitGain("Output",0.,-60.,6.);
  // macOS signals init at both WebView creation and attachment.
  mEditorInitFunc = [this]() { if (!editor_) openEditor(); };
  MakePreset("Drumform Studio",0.);
}
DrumformStudio::~DrumformStudio() {
  if (editor_) editor_->close();
  editor_.reset();
}
bool DrumformStudio::OnCanNavigateToURL(const char* url) {
  studio::trace("document navigation");
  if (url && !std::strncmp(url,"data:text/html",14) && loading_) {
    loading_ = false;
    return true;
  }
  return !url || !*url || !std::strcmp(url,"about:blank");
}
void DrumformStudio::initialSize() {
  if (standalone || sized_) return;
  sized_ = true;
  // Read only when the user opens an editor. Scanning and project playback
  // do not touch the filesystem. Size is local, outside sound and host state.
  try {
    auto path = studio::Paths::user().studio / "plugin-size.json";
    if (!studio::fs::is_regular_file(path)) return;
    auto size = studio::parseBounded(studio::readFile(path,256));
    int w = size.at("width"), h = size.at("height");
    if (!ConstrainEditorResize(w,h)) return;
#ifdef _WIN32
    RECT work{};
    if (SystemParametersInfoW(SPI_GETWORKAREA,0,&work,0)) {
      w = std::min(w,std::max(PLUG_MIN_WIDTH,int(work.right-work.left)-24));
      h = std::min(h,std::max(PLUG_MIN_HEIGHT,int(work.bottom-work.top)-92));
    }
#endif
    SetEditorSize(w,h);
  } catch (...) {}
}
#ifdef VST3_API
Steinberg::IPlugView* PLUGIN_API DrumformStudio::createView(const char* name) {
  initialSize();
  return iplug::Plugin::createView(name);
}
#endif
void DrumformStudio::OnParentWindowResize(int w, int h) {
  if (w < 1 || h < 1) return;
  if (!standalone && (w != GetEditorWidth() || h != GetEditorHeight())) resized_ = true;
  // Windows and macOS WebView delegates update the child view but leave the
  // old size in IPlugView::getSize(). Remember the size accepted by the host.
  if (!standalone || parent_) SetEditorSize(w,h);
  if (parent_) iplug::Plugin::OnParentWindowResize(w,h);
}
void DrumformStudio::requestSize(const std::string& action, int dx, int dy) {
  if (standalone || !parent_) return;
  if (action == "start") {
    startWidth_ = GetEditorWidth();
    startHeight_ = GetEditorHeight();
    return;
  }
  if (action == "default") {
    nextWidth_ = PLUG_WIDTH;
    nextHeight_ = PLUG_HEIGHT;
  } else if (action == "drag" && startWidth_) {
    nextWidth_ = startWidth_ + dx;
    nextHeight_ = startHeight_ + dy;
  } else return;
  ConstrainEditorResize(nextWidth_,nextHeight_);
}
void DrumformStudio::applySize() {
  if (!nextWidth_ || !parent_) return;
  int w = nextWidth_, h = nextHeight_;
  nextWidth_ = nextHeight_ = 0;
  if (w == GetEditorWidth() && h == GetEditorHeight()) return;
#ifdef VST3_API
  // The host owns the frame. Only resize our content on its onSize callback,
  // so a veto cannot clip the interface or change the remembered dimensions.
  if (auto* view = GetView()) view->Resize(w,h);
#elif defined(AU_API)
  // AUv2 hosts observe the frame of the returned Cocoa view.
  OnParentWindowResize(w,h);
#endif
}
void* DrumformStudio::OpenWindow(void* parent) {
  initialSize();
  studio::trace("open window");
  parent_ = parent;
  auto* view = iplug::Plugin::OpenWindow(parent);
#ifdef __APPLE__
  if (view) parent_ = view;
#endif
  return view;
}
void DrumformStudio::openEditor() {
  studio::trace("initialize editor");
  startDocument_ = false;
  try {
    if (editor_) editor_->close();
    if (!worker_) worker_ = studio::Worker::acquire();
    editor_ = std::make_shared<studio::Session>(worker_,history_,sampler_,
      [this](const std::string& js){ EvaluateJavaScript(js.c_str()); },
      [this](studio::Selection value){ select(std::move(value)); },
      [this](const auto& op, const auto& name, const auto& bytes) {
        return studio::exportFile(parent_,worker_->paths.music,op,name,bytes);
      });
    editor_->resize = [this](const std::string& action,int x,int y){requestSize(action,x,y);};
    {
      std::lock_guard<std::mutex> guard(stateMutex_);
      restored_ = false;
      editor_->restored(current_);
    }
    loading_ = true;
    LoadHTML(studio::document().c_str());
    EnableScroll(false);
  } catch (...) {
    studio::trace("editor initialization failed");
    loading_ = true;
    LoadHTML("<p>Could not open Drumform Studio. Close and reopen the editor.</p>");
  }
}
void DrumformStudio::CloseWindow() {
  studio::trace("close window");
  if (!standalone && resized_ && worker_) {
    int w = GetEditorWidth(), h = GetEditorHeight();
    if (ConstrainEditorResize(w,h)) {
      try {
        studio::writeFile(worker_->paths.studio/"plugin-size.json",
                          studio::Json{{"width",w},{"height",h}}.dump());
      } catch (...) {}
    }
    resized_ = false;
  }
  nextWidth_ = nextHeight_ = startWidth_ = startHeight_ = 0;
  if (editor_) editor_->close();
  editor_.reset();
  parent_ = nullptr;
  iplug::Plugin::CloseWindow();
}
void DrumformStudio::OnWebContentLoaded() {
  studio::trace("document loaded");
  iplug::Plugin::OnWebContentLoaded();
  startDocument_ = true;
}
void DrumformStudio::OnIdle() {
  applySize();
  auto editor = editor_;
  if (!editor) return;
  if (editor->reload || restored_.load()) {
    openEditor();
    return;
  }
  if (startDocument_) {
    // WKWebView's delegate discards script execution during page loading.
    // Start the bridge on the first UI tick after navigation finishes.
    startDocument_ = false;
    studio::trace("start bridge");
    EvaluateJavaScript("globalThis.drumformStart?.()");
  }
  editor->poll();
}
void DrumformStudio::OnMessageFromWebView(const char* text) {
  if (!editor_ || !text || restored_.load()) return;
  editor_->message(text);
}
void DrumformStudio::select(studio::Selection selection) {
  {
    std::lock_guard<std::mutex> guard(stateMutex_);
    if (restored_.load()) return;
    if (current_.hit != selection.hit) sampler_.select(selection.hit);
    current_ = std::move(selection);
  }
#ifdef VST3_API
  if (componentHandler) {
    Steinberg::FUnknownPtr<Steinberg::Vst::IComponentHandler2> handler(componentHandler);
    if (handler) handler->setDirty(true);
  }
#endif
}

void DrumformStudio::OnReset() {
  sampler_.reset(GetSampleRate());
  nTriggers_ = 0;
  SetTailSize(int(std::min(13. * GetSampleRate(),13000000.)));
}
void DrumformStudio::ProcessMidiMsg(const IMidiMsg& msg) {
  float velocity;
  if (msg.StatusMsg() == IMidiMsg::kNoteOn && msg.Velocity() > 0) velocity = msg.Velocity() / 127.f;
  else if (msg.StatusMsg() == IMidiMsg::kControlChange && (msg.mData1 == 120 || msg.mData1 == 123)) velocity = -1.f;
  else return;
  if (nTriggers_ >= int(triggers_.size())) return;
  int pos = nTriggers_++;
  while (pos > 0 && triggers_[pos-1].offset > msg.mOffset) {
    triggers_[pos] = triggers_[pos-1];
    --pos;
  }
  triggers_[pos] = {msg.mOffset,velocity};
}
void DrumformStudio::ProcessBlock(sample**, sample** outputs, int frames) {
  const int n = NOutChansConnected();
  sampler_.run<sample>(n > 0 ? outputs[0] : nullptr,n > 1 ? outputs[1] : nullptr,
                       frames,triggers_.data(),nTriggers_,GetParam(0)->DBToAmp());
  nTriggers_ = 0;
}
bool DrumformStudio::SerializeState(IByteChunk& chunk) const {
  try {
    std::lock_guard<std::mutex> guard(stateMutex_);
    const std::string bytes = studio::pack(current_);
    int n = int(bytes.size());
    if (chunk.Put(&n) < 0 || chunk.PutBytes(bytes.data(),n) < 0) return false;
    return SerializeParams(chunk);
  } catch (...) { return false; }
}
int DrumformStudio::UnserializeState(const IByteChunk& chunk, int start) {
  try {
    int n = 0;
    int pos = chunk.Get(&n,start);
    if (pos < 0 || n < 4 || n > chunk.Size() - pos) return -1;
    auto sound = studio::unpack(reinterpret_cast<const char*>(chunk.GetData()) + pos,size_t(n));
    pos = UnserializeParams(chunk,pos+n);
    if (pos < 0) return -1;
    std::lock_guard<std::mutex> guard(stateMutex_);
    current_ = std::move(sound);
    sampler_.select(current_.hit);
    restored_ = true;
    return pos;
  } catch (...) { return -1; }
}
