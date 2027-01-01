"""Prepare copies of iPlug2's macOS WebView sources for repeated DAW attachment."""
from pathlib import Path


def change(text, match, replacement):
    if text.count(match) != 1:
        raise ValueError(f"Review iPlug2 WebView compatibility at {match!r}")
    return text.replace(match, replacement)


def prepare_views(iplug: Path, dest: Path, update):
    source = iplug / "IPlug/Extras/WebView"
    note = "// Modified for Drumform Studio. Detach the old page and helper on close.\n"

    # The script handler directly references the plug-in. Disconnect it before
    # the closing web process can deliver a late message into another session.
    page = (source / "IPlugWebView_mac.mm").read_text(encoding="utf-8")
    page = change(page, "  [mWKWebView removeFromSuperview];", """  mWKWebView.navigationDelegate = nil;
  mWKWebView.UIDelegate = nil;
  [mWebConfig.userContentController removeScriptMessageHandlerForName:@"callback"];
  [mWKWebView stopLoading];
  mUIDelegate = nil;
#ifdef VST3_API
  // Our helper is a child of the DAW's persistent NSView in VST3.
  NSView* helper = mWKWebView.superview;
#endif
  [mWKWebView removeFromSuperview];
#ifdef VST3_API
  [helper removeFromSuperview];
#endif""")
    # Studio is a self-contained document. It needs no extra clipboard or
    # file access privileges, and should not depend on private WebKit keys.
    for setting in ['[webConfig setValue:@YES forKey:@"allowUniversalAccessFromFileURLs"];',
                    '[preferences setValue:@YES forKey:@"DOMPasteAllowed"];',
                    '[preferences setValue:@YES forKey:@"javaScriptCanAccessClipboard"];']:
        page = change(page, setting, "")
    update(dest / "StudioWebView_mac.mm", (note + page).encode())

    editor = (source / "IPlugWebViewEditorDelegate.mm").read_text(encoding="utf-8")
    editor = change(editor, "- (void) removeFromSuperview;\n",
                    "- (void) removeFromSuperview;\n- (void) disconnectStudio;\n")
    editor = change(editor, "- (void) removeFromSuperview\n{", """- (void) disconnectStudio
{
  mDelegate = nullptr;
}
- (void) removeFromSuperview
{""")
    editor = change(editor, "  mDelegate->CloseWindow();", """  auto* delegate = mDelegate;
  mDelegate = nullptr;
  if (delegate) delegate->CloseWindow();""")
    editor = change(editor, "  [pHelperView release];", """  [(IPLUG_WKWEBVIEW_EDITOR_HELPER*)pHelperView disconnectStudio];
  [pHelperView release];""")
    editor = change(editor, "  PLATFORM_VIEW* pParentView = (PLATFORM_VIEW*) pParent;",
                    """  // A DAW can open the same editor many times before destroying the instrument.
  IPLUG_WKWEBVIEW_EDITOR_HELPER* old = (IPLUG_WKWEBVIEW_EDITOR_HELPER*)mView;
  [old disconnectStudio];
  [old release];
  mView = nullptr;
  PLATFORM_VIEW* pParentView = (PLATFORM_VIEW*) pParent;""")
    update(dest / "StudioEditor_mac.mm", (note + editor).encode())
