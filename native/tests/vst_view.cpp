// Small VST3 integration host. Run only with a disposable Studio profile.
// Load a packed fixture before opening any windows, then exercise the view
// against one persistent parent. No audio device, generation or network.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include "pluginterfaces/base/ipluginbase.h"
#include "pluginterfaces/gui/iplugview.h"
#include "pluginterfaces/vst/ivstcomponent.h"
#include "pluginterfaces/vst/ivsteditcontroller.h"
#include "public.sdk/source/vst/hosting/hostclasses.h"
#include "public.sdk/source/common/memorystream.h"
#ifdef _WIN32
#include <windows.h>
#else
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#ifdef require
#undef require
#endif
#endif

using namespace Steinberg;
using namespace Steinberg::Vst;
namespace fs = std::filesystem;

static void require(bool ok, const char* message) {
  if (!ok) {
    fprintf(stderr,"VST3 host failed: %s\n",message);
    std::exit(1);
  }
}
static void pump(int ms) {
#ifdef _WIN32
  auto end = GetTickCount64()+ms;
  do {
    MSG msg;
    while (PeekMessageW(&msg,nullptr,0,0,PM_REMOVE)) {
      TranslateMessage(&msg);
      DispatchMessageW(&msg);
    }
    Sleep(2);
  } while (GetTickCount64()<end);
#else
  @autoreleasepool {
    [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:ms/1000.]];
  }
#endif
}

struct Frame : IPlugFrame {
  void* parent;
  bool permit = true;
  explicit Frame(void* p): parent(p) { FUNKNOWN_CTOR }
  DECLARE_FUNKNOWN_METHODS
  tresult PLUGIN_API resizeView(IPlugView* v, ViewRect* request) override {
    if (!request || !v) return kInvalidArgument;
    if (!permit) return kResultFalse;
    require(v->checkSizeConstraint(request) == kResultTrue,"constraints");
    int w = request->getWidth(), h = request->getHeight();
#ifdef _WIN32
    SetWindowPos(static_cast<HWND>(parent),nullptr,0,0,w,h,SWP_NOMOVE|SWP_NOZORDER|SWP_NOACTIVATE);
#else
    [[(NSView*)parent window] setContentSize:NSMakeSize(w,h)];
#endif
    return v->onSize(request);
  }
};
IMPLEMENT_FUNKNOWN_METHODS(Frame,IPlugFrame,IPlugFrame::iid)

static void expectSize(IPlugView* v, int w, int h) {
  ViewRect actual;
  require(v->getSize(&actual)==kResultOk && actual.getWidth()==w && actual.getHeight()==h,"view size");
}
static std::string save(IComponent* source) {
  auto bytes = owned(new MemoryStream());
  require(source->getState(bytes)==kResultOk && bytes->getSize()>100000,"empty state");
  return {static_cast<const char*>(bytes->getData()),size_t(bytes->getSize())};
}

#ifdef __APPLE__
static WKWebView* browser(NSView* parent) {
  if ([parent isKindOfClass:[WKWebView class]]) return (WKWebView*)parent;
  for (NSView* child in parent.subviews)
    if (auto* found = browser(child)) return found;
  return nil;
}
static bool js(WKWebView* web, NSString* expression) {
  __block bool done = false, result = false;
  [web evaluateJavaScript:expression completionHandler:^(id value,NSError* error) {
    result = !error && [value respondsToSelector:@selector(boolValue)] && [value boolValue];
    done = true;
  }];
  for (int i=0;i<80 && !done;++i) pump(25);
  return done && result;
}
static void checkPanel(Frame* frame, IPlugView* v) {
  auto* web = browser((NSView*)frame->parent);
  require(web!=nil,"missing WebKit child");
  bool ready = false;
  for (int i=0;i<75 && !ready;++i) {
    pump(100);
    ready = js(web,@"document.querySelector('#save')?.disabled===false && "
                     "!!document.querySelector('#resize-instrument') && !document.querySelector('#native-model').open");
  }
  require(ready,"saved hit not available in editor");
  auto move = @"document.querySelector('#resize-instrument').dispatchEvent(new KeyboardEvent("
                "'keydown',{key:'ArrowRight',shiftKey:true,bubbles:true})); true";
  frame->permit = false;
  require(js(web,move),"send vetoed gesture");
  pump(300);
  expectSize(v,1184,768);
  frame->permit = true;
  require(js(web,move),"send grip gesture");
  pump(400);
  expectSize(v,1248,768);
  require(NSEqualSizes(web.frame.size,NSMakeSize(1248,768)),"WebKit did not follow the host");
}
#endif

static void exercise(IPluginFactory* factory, void* window, const char* platform, const char* fixture) {
  PClassInfo cls;
  require(factory && factory->getClassInfo(0,&cls)==kResultOk,"class");
  auto app = owned(new HostApplication());
  IComponent* source = nullptr;
  require(factory->createInstance(cls.cid,IComponent::iid,(void**)&source)==kResultOk,"instance");
  require(source->initialize(app)==kResultOk,"initialization");
  IEditController* controller = nullptr;
  require(source->queryInterface(IEditController::iid,(void**)&controller)==kResultOk,"controller");
  require(controller->getParameterCount()==1,"unexpected host controls");

  int32 bytes = int32(fs::file_size(fixture));
  std::string block(sizeof(bytes)+bytes+sizeof(double)+sizeof(int32),0);
  std::memcpy(block.data(),&bytes,sizeof(bytes));
  require(bool(std::ifstream(fixture,std::ios::binary).read(block.data()+sizeof(bytes),bytes)),"fixture");
  auto state = owned(new MemoryStream(block.data(),block.size()));
  require(source->setState(state)==kResultOk,"recall");
  auto original = save(source);
  auto frame = owned(new Frame(window));
  auto open = [&] {
    auto* v = controller->createView(ViewType::kEditor);
    require(v && v->canResize()==kResultTrue,"resizable editor");
    v->setFrame(frame);
    ViewRect size;
    require(v->getSize(&size)==kResultOk,"initial size");
    require(v->attached(window,platform)==kResultOk,"attach");
    require(frame->resizeView(v,&size)==kResultOk,"initial layout");
    return v;
  };
  auto close = [](IPlugView* v) {
    require(v->removed()==kResultOk,"detach");
    v->setFrame(nullptr);
    v->release();
  };
  for (int i=0; i<8; ++i) {
    auto* v = open();
    pump(5+i*8);
    close(v);
#ifdef __APPLE__
    require([(NSView*)window subviews].count==0,"leaked plug-in view in host container");
#endif
  }
  auto* view = open();
  for (ViewRect target : {ViewRect(0,0,1,1),ViewRect(0,0,3200,1800),ViewRect(0,0,1184,768)}) {
    require(frame->resizeView(view,&target)==kResultOk,"onSize");
    expectSize(view,target.getWidth(),target.getHeight());
    require(target.getWidth()>=760 && target.getHeight()>=580 &&
            target.getWidth()<=1920 && target.getHeight()<=1250,"bounds");
  }
  pump(1000);
  close(view);
  view = open();
  expectSize(view,1184,768);
#ifdef __APPLE__
  checkPanel(frame.get(),view);
#else
  pump(1800);
#endif
  require(original==save(source),"editor changed the sound");
  close(view);
  pump(150);
  controller->release();
  source->terminate();
  source->release();
  factory->release();
  pump(250);
  fprintf(stderr,"VST3 host: rapid close, resize constraints, reopen and offline state passed\n");
}

int main(int argc,char** argv) {
  require(argc==3 && getenv("DRUMFORM_STUDIO_DIR") && getenv("DRUMFORM_GGUF"),
          "set a test profile and nonexistent model path, then supply a module and a .state fixture");
#ifdef _WIN32
  // The host intentionally does not initialize COM first.
  auto lib = LoadLibraryW(fs::path(argv[1]).c_str());
  require(lib!=nullptr,"load Windows module");
  auto init = reinterpret_cast<bool(*)()>(GetProcAddress(lib,"InitDll"));
  auto get = reinterpret_cast<IPluginFactory*(*)()>(GetProcAddress(lib,"GetPluginFactory"));
  auto leave = reinterpret_cast<bool(*)()>(GetProcAddress(lib,"ExitDll"));
  require(init && get && leave && init(),"module exports");
  auto window=CreateWindowExW(0,L"STATIC",L"Test",WS_POPUP,0,0,1024,694,nullptr,nullptr,GetModuleHandle(nullptr),nullptr);
  require(window!=nullptr,"window");
  exercise(get(),window,kPlatformTypeHWND,argv[2]);
  DestroyWindow(window);
  leave();
  FreeLibrary(lib);
#else
  @autoreleasepool {
    [NSApplication sharedApplication];
    [NSApp finishLaunching];
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]] isDirectory:YES];
    CFBundleRef bundle = CFBundleCreate(nullptr,(__bridge CFURLRef)url);
    require(bundle && CFBundleLoadExecutable(bundle),"load Mac bundle");
    auto init = (bool(*)(CFBundleRef))CFBundleGetFunctionPointerForName(bundle,CFSTR("bundleEntry"));
    auto get = (IPluginFactory*(*)())CFBundleGetFunctionPointerForName(bundle,CFSTR("GetPluginFactory"));
    auto leave = (bool(*)())CFBundleGetFunctionPointerForName(bundle,CFSTR("bundleExit"));
    require(init && get && leave && init(bundle),"bundle exports");
    NSWindow* win = [[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,1024,694)
        styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
    win.releasedWhenClosed=NO;
    [win orderFrontRegardless];
    exercise(get(),(__bridge void*)win.contentView,kPlatformTypeNSView,argv[2]);
    [win close];
    leave();
    CFRelease(bundle);
  }
#endif
  return 0;
}
