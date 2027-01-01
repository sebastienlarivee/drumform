#include "Export.h"
#include <windows.h>
#include <shlobj.h>
#include <commdlg.h>
#include <wrl/client.h>

namespace studio {
using Microsoft::WRL::ComPtr;

bool exportFile(void* parent, const fs::path& folder, const std::string& op,
                const std::string& name, const std::string& bytes) {
  HWND owner = static_cast<HWND>(parent);
  if (op == "save") {
    bool wav = fs::path(name).extension() == ".wav";
    wchar_t buffer[32768]{};
    auto suggested = fs::u8path(name).wstring();
    std::copy(suggested.begin(),suggested.end(),buffer);
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = owner;
    dialog.lpstrFilter = wav ? L"24-bit WAV\0*.wav\0" : L"Drumform preset\0*.json\0";
    dialog.lpstrDefExt = wav ? L"wav" : L"json";
    dialog.lpstrFile = buffer;
    dialog.nMaxFile = 32768;
    dialog.Flags = OFN_EXPLORER | OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetSaveFileNameW(&dialog)) {
      if (CommDlgExtendedError()) throw std::runtime_error("Cannot open the save dialog.");
      return false;
    }
    writeFile(fs::path(buffer),bytes);
    return true;
  }
  if (op == "folder") {
    fs::create_directories(folder);
    if (INT_PTR(ShellExecuteW(owner,L"open",folder.c_str(),nullptr,nullptr,SW_SHOWNORMAL)) <= 32)
      throw std::runtime_error("Could not open Music / Drumform");
    return true;
  }

  auto file = uniqueFile(folder,name,bytes);
  struct OleScope {
    HRESULT initialized = OleInitialize(nullptr);
    ~OleScope() { if (SUCCEEDED(initialized)) OleUninitialize(); }
  } ole;
  if (FAILED(ole.initialized)) throw std::runtime_error("Use Save WAV in this host.");
  PIDLIST_ABSOLUTE pidl = nullptr;
  HRESULT hr = SHParseDisplayName(file.c_str(),nullptr,&pidl,0,nullptr);
  if (FAILED(hr)) throw std::runtime_error("Could not open the drag file.");
  ComPtr<IShellFolder> parentFolder;
  PCUITEMID_CHILD item;
  hr = SHBindToParent(pidl,IID_PPV_ARGS(&parentFolder),&item);
  ComPtr<IDataObject> data;
  if (SUCCEEDED(hr))
    hr = parentFolder->GetUIObjectOf(owner,1,&item,IID_IDataObject,nullptr,reinterpret_cast<void**>(data.GetAddressOf()));
  CoTaskMemFree(pidl);
  if (FAILED(hr)) throw std::runtime_error("Could not start dragging. The WAV is in Music / Drumform.");
  DWORD effect = DROPEFFECT_NONE;
  hr = SHDoDragDrop(owner,data.Get(),nullptr,DROPEFFECT_COPY,&effect);
  if (FAILED(hr)) throw std::runtime_error("Drag unavailable. Use Save WAV.");
  return effect != DROPEFFECT_NONE;
}
} // namespace studio
