// Exercise the Audio Unit as an instrument in an independent offline host.
// The AU generates in its WebKit editor, we save it, then a *second* instance
// plays the saved state with no editor or connection to an audio device.
#import <Cocoa/Cocoa.h>
#import <AudioToolbox/AudioToolbox.h>
#import <AudioUnit/AUCocoaUIView.h>
#import <WebKit/WebKit.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool ok, const char* reason) {
  if (!ok) {
    fprintf(stderr, "AU host: %s\n",reason);
    std::exit(1);
  }
}
static void expect(OSStatus err, const char* action) {
  if (err) fprintf(stderr, "AudioUnit OSStatus %d\n",int(err));
  check(err == noErr,action);
}
static AudioUnit makeUnit(AudioComponent component) {
  AudioUnit unit = nullptr;
  expect(AudioComponentInstanceNew(component,&unit),"create instance");
  AudioStreamBasicDescription fmt = {};
  fmt.mSampleRate = 44100;
  fmt.mFormatID = kAudioFormatLinearPCM;
  fmt.mFormatFlags = kAudioFormatFlagsNativeFloatPacked | kAudioFormatFlagIsNonInterleaved;
  fmt.mChannelsPerFrame = 2;
  fmt.mBitsPerChannel = 32;
  fmt.mFramesPerPacket = 1;
  fmt.mBytesPerPacket = fmt.mBytesPerFrame = sizeof(float);
  expect(AudioUnitSetProperty(unit,kAudioUnitProperty_StreamFormat,kAudioUnitScope_Output,0,
                              &fmt,sizeof(fmt)),"set stereo output");
  expect(AudioUnitInitialize(unit),"initialize");
  return unit;
}
static NSDictionary* state(AudioUnit unit) {
  CFPropertyListRef result = nullptr;
  UInt32 size = sizeof(result);
  expect(AudioUnitGetProperty(unit,kAudioUnitProperty_ClassInfo,kAudioUnitScope_Global,0,
                              &result,&size),"serialize preset");
  return (__bridge_transfer NSDictionary*)result;
}
static WKWebView* findBrowser(NSView* view) {
  if ([view isKindOfClass:[WKWebView class]]) return (WKWebView*)view;
  for (NSView* child in view.subviews) {
    if (auto* browser = findBrowser(child)) return browser;
  }
  return nil;
}
static void checkGrip(NSView* view) {
  auto* browser = findBrowser(view);
  check(browser!=nil,"missing WebKit editor");
  NSSize initial = view.frame.size;
  [browser evaluateJavaScript:
      @"document.querySelector('#resize-instrument').dispatchEvent(new KeyboardEvent('keydown',"
       "{key:'ArrowRight',shiftKey:true,bubbles:true}))"
      completionHandler:nil];
  NSDate* limit = [NSDate dateWithTimeIntervalSinceNow:3];
  while (limit.timeIntervalSinceNow > 0 && view.frame.size.width==initial.width)
    [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.05]];
  fprintf(stderr,"AU host: width %.0f to %.0f, child %.0f\n",initial.width,view.frame.size.width,
          browser.frame.size.width);
  check(view.frame.size.width==initial.width+64 && view.frame.size.height==initial.height &&
        NSEqualSizes(view.frame.size,browser.frame.size),"Audio Unit resize");
}
static std::vector<float> play(AudioUnit unit) {
  constexpr UInt32 block = 256, offset = 49;
  std::vector<float> out;
  AudioTimeStamp stamp = {};
  stamp.mFlags = kAudioTimeStampSampleTimeValid;
  expect(MusicDeviceMIDIEvent(unit,0x90,36,127,offset),"send MIDI");
  float peak = 0;
  for (int b=0;b<20;++b) {
    float left[block] = {}, right[block] = {};
    struct { UInt32 n; AudioBuffer buffers[2]; } dst =
        {2,{{1,sizeof(left),left},{1,sizeof(right),right}}};
    AudioUnitRenderActionFlags flags = 0;
    stamp.mSampleTime = b * block;
    expect(AudioUnitRender(unit,&flags,&stamp,0,block,reinterpret_cast<AudioBufferList*>(&dst)),
           "render MIDI note");
    for (UInt32 i=0;i<block;++i) {
      for (float x : {left[i],right[i]}) {
        check(std::isfinite(x),"non-finite sample");
        if (b==0 && i<offset) check(x == 0,"note played too early");
        peak = std::max(peak,std::abs(x));
        out.push_back(x);
      }
    }
  }
  fprintf(stderr,"AU host: peak %.5f\n",peak);
  check(peak>.05f,"silent MIDI playback");
  return out;
}
int main() {
  @autoreleasepool {
    [NSApplication sharedApplication];
    [NSApp finishLaunching];
    AudioComponentDescription desc = {kAudioUnitType_MusicDevice,'DfS1','SLrv',0,0};
    auto component = AudioComponentFindNext(nullptr,&desc);
    check(component != nullptr,"component missing");
    auto a = makeUnit(component);
    AudioUnitCocoaViewInfo ui = {};
    UInt32 size = sizeof(ui);
    expect(AudioUnitGetProperty(a,kAudioUnitProperty_CocoaUI,kAudioUnitScope_Global,0,&ui,&size),
           "read Cocoa factory");
    NSURL* url = (__bridge_transfer NSURL*)ui.mCocoaAUViewBundleLocation;
    NSString* name = (__bridge_transfer NSString*)ui.mCocoaAUViewClass[0];
    NSBundle* bundle = [NSBundle bundleWithURL:url];
    Class cls = [bundle classNamed:name];
    check(cls != Nil,"view factory not found in bundle");
    id<AUCocoaUIBase> factory = [[cls alloc] init];
    NSView* view = [factory uiViewForAudioUnit:a withSize:NSMakeSize(1024,694)];
    check(view != nil,"editor did not open");
    NSWindow* win = [[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,1024,694)
        styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
    win.releasedWhenClosed = NO;
    [win.contentView addSubview:view];
    [win orderFrontRegardless];
    NSDictionary* project = nil;
    NSDate* limit = [NSDate dateWithTimeIntervalSinceNow:55];
    while (limit.timeIntervalSinceNow > 0 && !project) {
      @autoreleasepool {
        [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.2]];
        NSDictionary* candidate = state(a);
        NSData* data = candidate[@"data"];
        if (data.length > 100000) {
          NSData* tag = [@"DFRM" dataUsingEncoding:NSASCIIStringEncoding];
          check([data rangeOfData:tag options:0 range:NSMakeRange(0,data.length)].location!=NSNotFound,
                "missing embedded recipe");
          project = candidate;
        }
      }
    }
    check(project!=nil,"editor did not save a generated hit");
    checkGrip(view);
    fprintf(stderr,"AU host: saved %lu bytes\n",(unsigned long)[project[@"data"] length]);
    auto baseline = play(a);
    [view removeFromSuperview];
    [win close];
    view = nil;
    factory = nil;
    expect(AudioUnitUninitialize(a),"uninitialize first instance");
    expect(AudioComponentInstanceDispose(a),"dispose first instance");

    auto b = makeUnit(component);
    auto saved = (__bridge CFPropertyListRef)project;
    expect(AudioUnitSetProperty(b,kAudioUnitProperty_ClassInfo,kAudioUnitScope_Global,0,
                                &saved,sizeof(saved)),"load preset");
    check(play(b)==baseline,"different samples after project restoration");
    expect(AudioUnitUninitialize(b),"uninitialize second instance");
    expect(AudioComponentInstanceDispose(b),"dispose second instance");
    fprintf(stderr,"AU host: editor, MIDI offset and sample-exact offline recall passed\n");
  }
  return 0;
}
