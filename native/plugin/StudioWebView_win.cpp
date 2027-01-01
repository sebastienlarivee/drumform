// Windows implementation of iPlug2's IWebView for Studio's single embedded
// document. No navigation, shell URL handler, browser downloads or disk pages.
// The controller is created asynchronously. Closing an editor invalidates both
// pending creation callbacks and all event handlers, even on a quick reopen.
#include <windows.h>
#include <shlobj.h>
#include <wrl.h>
#include <wil/com.h>
#include <WebView2.h>
#include <algorithm>
#include "config.h"
#include <cmath>
#include <memory>
#include <string>
#include <vector>
#include "IPlugWebView.h"
#include "IPlugPaths.h"

extern float GetScaleForHWND(HWND hwnd);
using Microsoft::WRL::Callback;
BEGIN_IPLUG_NAMESPACE

class IWebViewImpl {
  // Most DAWs already establish an STA. Own a matching COM reference for
  // the view so the editor can also open without a running audio device.
  // Declared first on Page so all WebView2 objects are released before it.
  struct Apartment {
    const HRESULT result = CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED);
    const DWORD thread = GetCurrentThreadId();
    ~Apartment() {
      if (SUCCEEDED(result) && GetCurrentThreadId()==thread) CoUninitialize();
    }
  };
  struct Page {
    Apartment apartment;
    explicit Page(IWebView* owner, HWND parent) : host(owner), window(parent) {}
    IWebView* const host;
    HWND const window;
    HWND message = nullptr;
    RECT bounds{};
    double zoom = 1;
    bool visible = true;
    wil::com_ptr<ICoreWebView2Controller> controller;
    wil::com_ptr<ICoreWebView2> view;
    void failed(const wchar_t* problem = nullptr) {
      if (message || !IsWindow(window)) return;
      message = CreateWindowExW(0, L"STATIC",
        problem ? problem : L"Drumform Studio needs Microsoft Edge WebView2.\nInstall or repair the Evergreen Runtime, then reopen the editor.",
        WS_CHILD|WS_VISIBLE|SS_CENTER, 10, 32, bounds.right-20, 88, window, nullptr, nullptr, nullptr);
    }
    ~Page() {
      if (controller) controller->Close();
      if (message && GetParent(message)==window) DestroyWindow(message);
    }
  };
  std::shared_ptr<Page> page;
  using Ticket = std::weak_ptr<Page>;

  static bool connect(const std::shared_ptr<Page>& p) {
    auto& view = p->view;
    wil::com_ptr<ICoreWebView2Settings> settings;
    if (FAILED(view->get_Settings(&settings))) return false;
    settings->put_AreDefaultContextMenusEnabled(FALSE);
    settings->put_AreDevToolsEnabled(FALSE);
    settings->put_IsStatusBarEnabled(FALSE);
    settings->put_IsZoomControlEnabled(FALSE);
    settings->put_IsWebMessageEnabled(TRUE);
    Ticket ticket = p;
    EventRegistrationToken id{};
    if (FAILED(view->add_WebMessageReceived(
        Callback<ICoreWebView2WebMessageReceivedEventHandler>(
          [ticket](ICoreWebView2*, ICoreWebView2WebMessageReceivedEventArgs* args) -> HRESULT {
            auto p = ticket.lock();
            wil::unique_cotaskmem_string json;
            if (p && SUCCEEDED(args->get_WebMessageAsJson(&json)) && json) {
              WDL_String text;
              UTF16ToUTF8(text,json.get());
              p->host->OnMessageFromWebView(text.Get());
            }
            return S_OK;
          }).Get(),&id))) return false;
    if (FAILED(view->add_NavigationStarting(
        Callback<ICoreWebView2NavigationStartingEventHandler>(
          [ticket](ICoreWebView2*, ICoreWebView2NavigationStartingEventArgs* args) -> HRESULT {
            auto p = ticket.lock();
            wil::unique_cotaskmem_string uri;
            WDL_String url;
            if (!p || FAILED(args->get_Uri(&uri)) || !uri) return args->put_Cancel(TRUE);
            UTF16ToUTF8(url,uri.get());
            return args->put_Cancel(!p->host->OnCanNavigateToURL(url.Get()));
          }).Get(),&id))) return false;
    if (FAILED(view->add_NavigationCompleted(
        Callback<ICoreWebView2NavigationCompletedEventHandler>(
          [ticket](ICoreWebView2*, ICoreWebView2NavigationCompletedEventArgs* args) -> HRESULT {
            auto p = ticket.lock();
            BOOL ok = FALSE;
            if (p && SUCCEEDED(args->get_IsSuccess(&ok)) && ok) p->host->OnWebContentLoaded();
            return S_OK;
          }).Get(),&id))) return false;
    if (FAILED(view->add_NewWindowRequested(
        Callback<ICoreWebView2NewWindowRequestedEventHandler>(
          [](ICoreWebView2*, ICoreWebView2NewWindowRequestedEventArgs* args) -> HRESULT {
            return args->put_Handled(TRUE);
          }).Get(),&id))) return false;
    auto newer = view.try_query<ICoreWebView2_4>();
    if (newer) newer->add_DownloadStarting(
        Callback<ICoreWebView2DownloadStartingEventHandler>(
          [](ICoreWebView2*, ICoreWebView2DownloadStartingEventArgs* args) -> HRESULT {
            return args->put_Cancel(TRUE);
          }).Get(),&id);
    return true;
  }

  static HRESULT ready(const Ticket& ticket, HRESULT result, ICoreWebView2Controller* controller) {
    auto p = ticket.lock();
    if (!p || !IsWindow(p->window)) {
      if (controller) controller->Close();
      return S_OK;
    }
    if (FAILED(result) || !controller || FAILED(controller->get_CoreWebView2(&p->view)) || !p->view || !connect(p)) {
      if (controller) controller->Close();
      p->failed();
      return S_OK;
    }
    p->controller = controller;
    controller->SetBoundsAndZoomFactor(p->bounds,p->zoom);
    controller->put_IsVisible(p->visible);
    p->host->OnWebViewReady();
    return S_OK;
  }

  IWebView* const owner;
 public:
  explicit IWebViewImpl(IWebView* owner) : owner(owner) {}
  void* OpenWebView(void* parent, float x,float y,float w,float h,float scale) {
    page = std::make_shared<Page>(owner,static_cast<HWND>(parent));
    SetWebViewBounds(x,y,w,h,scale);
    if (FAILED(page->apartment.result)) {
      page->failed(L"This host could not open a WebView2 editor on its UI thread.\nUse the standalone app to make a WAV instead.");
      return parent;
    }
    Ticket ticket = page;
    wil::unique_cotaskmem_string local;
    if (FAILED(SHGetKnownFolderPath(FOLDERID_LocalAppData,0,nullptr,&local))) {
      page->failed();
      return parent;
    }
    const std::wstring profile = std::wstring(local.get()) + L"\\Drumform\\WebView2";
    HRESULT hr = CreateCoreWebView2EnvironmentWithOptions(nullptr,profile.c_str(),nullptr,
      Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
        [ticket](HRESULT result,ICoreWebView2Environment* env) -> HRESULT {
          auto p = ticket.lock();
          if (!p || !IsWindow(p->window)) return S_OK;
          if (FAILED(result) || !env || FAILED(env->CreateCoreWebView2Controller(p->window,
              Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
                [ticket](HRESULT result, ICoreWebView2Controller* ctrl) -> HRESULT {
                  return ready(ticket,result,ctrl);
                }).Get()))) p->failed();
          return S_OK;
        }).Get());
    if (FAILED(hr)) page->failed();
    return parent;
  }
  void CloseWebView() { page.reset(); }
  void HideWebView(bool hide) {
    if (!page) return;
    page->visible = !hide;
    if (page->controller) page->controller->put_IsVisible(!hide);
  }
  void SetWebViewBounds(float x,float y,float w,float h,float scale) {
    if (!page) return;
    // WM_SIZE and VST3 onSize already supply physical client pixels. WebView2
    // accounts for monitor DPI itself. Only scale down when the content would
    // otherwise fall below Studio's smallest complete layout.
    const auto dpi = std::max(1.f, GetScaleForHWND(page->window));
    auto px = [](float value) {return static_cast<LONG>(std::ceil(value));};
    page->bounds = {px(x),px(y),px(x+w),px(y+h)};
    page->zoom = std::max(.25f,std::min({scale,w/(PLUG_MIN_WIDTH*dpi),h/(PLUG_MIN_HEIGHT*dpi)}));
    if (page->controller) page->controller->SetBoundsAndZoomFactor(page->bounds,page->zoom);
  }
  void LoadHTML(const char* html) {
    if (!page || !page->view || !html) return;
    std::vector<wchar_t> text(UTF8ToUTF16Len(html));
    UTF8ToUTF16(text.data(),html,static_cast<int>(text.size()));
    if (FAILED(page->view->NavigateToString(text.data()))) page->failed();
  }
  void EvaluateJavaScript(const char* script, IWebView::completionHandlerFunc fn) {
    if (!page || !page->view || !script) return;
    std::vector<wchar_t> text(UTF8ToUTF16Len(script));
    UTF8ToUTF16(text.data(),script,static_cast<int>(text.size()));
    if (!fn) { page->view->ExecuteScript(text.data(),nullptr); return; }
    Ticket ticket = page;
    page->view->ExecuteScript(text.data(),Callback<ICoreWebView2ExecuteScriptCompletedHandler>(
      [ticket,fn](HRESULT result,LPCWSTR json) -> HRESULT {
        if (!ticket.expired() && SUCCEEDED(result) && json) {
          WDL_String value;
          UTF16ToUTF8(value,json);
          fn(value.Get());
        }
        return S_OK;
      }).Get());
  }
  void LoadURL(const char*) {}
  void LoadFile(const char*,const char*) {}
  void ReloadPageContent() {}
  void EnableScroll(bool) {}
  void EnableInteraction(bool) {}
  void GetWebRoot(WDL_String& path) const { path.Set(""); }
  void GetLocalDownloadPathForFile(const char*,WDL_String& path) { path.Set(""); }
};
END_IPLUG_NAMESPACE
#include "IPlugWebView.cpp"
