#import <Cocoa/Cocoa.h>
#include "Export.h"

@interface SLDrumformDragSource : NSObject <NSDraggingSource>
@end
@implementation SLDrumformDragSource
- (NSDragOperation)draggingSession:(NSDraggingSession*)session sourceOperationMaskForDraggingContext:(NSDraggingContext)ctx {
  return NSDragOperationCopy;
}
@end

namespace studio {
bool exportFile(void* parent, const fs::path& folder, const std::string& op,
                const std::string& name, const std::string& bytes) {
  @autoreleasepool {
    NSView* view = (__bridge NSView*)parent;
    if (op == "save") {
      NSSavePanel* panel = [NSSavePanel savePanel];
      panel.nameFieldStringValue = [NSString stringWithUTF8String:name.c_str()];
      panel.canCreateDirectories = YES;
      if ([panel runModal] != NSModalResponseOK) return false;
      writeFile(fs::path(panel.URL.fileSystemRepresentation),bytes);
      return true;
    }
    if (op == "folder") {
      fs::create_directories(folder);
      return [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithFileSystemRepresentation:folder.c_str()
        isDirectory:YES relativeToURL:nil]];
    }
    auto file = uniqueFile(folder,name,bytes);
    if (!view.window || !(NSEvent.pressedMouseButtons & 1))
      throw std::runtime_error("The WAV is in Music / Drumform. Keep holding the button to drag.");
    NSURL* url = [NSURL fileURLWithFileSystemRepresentation:file.c_str() isDirectory:NO relativeToURL:nil];
    NSDraggingItem* item = [[NSDraggingItem alloc] initWithPasteboardWriter:url];
    NSImage* icon = [NSWorkspace.sharedWorkspace iconForFile:url.path];
    NSPoint at = view.window.mouseLocationOutsideOfEventStream;
    NSPoint origin = [view convertPoint:at fromView:nil];
    [item setDraggingFrame:NSMakeRect(origin.x - 16, origin.y - 16, 32, 32) contents:icon];
    NSEvent* event = [NSEvent mouseEventWithType:NSEventTypeLeftMouseDragged location:at
      modifierFlags:NSEvent.modifierFlags timestamp:NSProcessInfo.processInfo.systemUptime
      windowNumber:view.window.windowNumber context:nil eventNumber:0 clickCount:1 pressure:1];
    static SLDrumformDragSource* source = [[SLDrumformDragSource alloc] init];
    [view beginDraggingSessionWithItems:@[item] event:event source:source];
    return true;
  }
}
} // namespace studio
