"""Specialize the pinned iPlug2 app host for a zero-input instrument.

Generate two source files in the build tree only. Keep the original iPlug2
notices and leave the upstream checkout and DAW plug-in targets unchanged.
"""
from pathlib import Path


def replace_between(text, start, stop, replacement):
    a = text.index(start)
    b = text.index(stop, a + len(start))
    return text[:a] + replacement + text[b:]


def prepare(iplug: Path, dest: Path, update):
    source = iplug / "IPlug/APP"
    note = "// Modified for Drumform Studio. Stereo output only, no microphone or ASIO SDK.\n"
    host = (source / "IPlugAPP_host.cpp").read_text(encoding="utf-8")
    host = replace_between(host, "  if (mState.mAudioDriverType == kDeviceASIO)",
                           "#elif defined OS_MAC", """  mDAC = std::make_unique<RtAudio>(
    mState.mAudioDriverType == 1 ? RtAudio::WINDOWS_DS : RtAudio::WINDOWS_WASAPI);
""")
    host = replace_between(host, "#if defined OS_WIN\n  // ASIO has one device",
                           "  auto outputID =", "")
    # InitAudio already sends nullptr for input. Don't check for a separate
    # capture device or present a modal error on an output-only system.
    host = replace_between(host, "  if (!inputID)\n", "  if (!outputID)\n", "")
    host = host.replace("if (inputID && outputID)", "if (outputID)")
    host = host.replace("InitAudio(inputID.value(),", "InitAudio(outputID.value(),")
    update(dest / "StudioHost.cpp", (note + host).encode())

    dialog = (source / "IPlugAPP_dialog.cpp").read_text(encoding="utf-8")
    dialog = dialog.replace('#include "asio.h"', "")
    dialog = replace_between(dialog, "  int driverType = (int) SendDlgItemMessage",
                             "#endif", """  Button_Enable(GetDlgItem(hwndDlg, IDC_BUTTON_OS_DEV_SETTINGS), FALSE);
""")
    dialog = replace_between(dialog, "#ifdef OS_WIN\n  if (driverType == kDeviceASIO)",
                             "  SendDlgItemMessage(hwndDlg,IDC_COMBO_AUDIO_OUT_DEV,CB_SETCURSEL", "")
    dialog = replace_between(dialog, "  if (mAudioInputDevIDs.size())\n  {\n    inputDevInfo",
                             "  if (mAudioOutputDevIDs.size())", """  EnableWindow(GetDlgItem(hwndDlg,IDC_COMBO_AUDIO_IN_DEV), FALSE);
  EnableWindow(GetDlgItem(hwndDlg,IDC_COMBO_AUDIO_IN_L), FALSE);
  EnableWindow(GetDlgItem(hwndDlg,IDC_COMBO_AUDIO_IN_R), FALSE);

""")
    dialog = dialog.replace("PopulateSampleRateList(hwndDlg, &inputDevInfo, &outputDevInfo);",
                            "PopulateSampleRateList(hwndDlg, &outputDevInfo, &outputDevInfo);")
    dialog = dialog.replace('(LPARAM)"DirectSound"', '(LPARAM)"WASAPI"')
    dialog = dialog.replace('(LPARAM)"ASIO"', '(LPARAM)"DirectSound"')
    dialog = replace_between(dialog, "            if ( (_this->mState.mAudioDriverType == kDeviceASIO)",
                             "            #elif defined OS_MAC", "")
    if "ASIOControlPanel" in dialog or "inputID.value()" in host:
        raise RuntimeError("Check pinned iPlug2 app host")
    update(dest / "StudioDialog.cpp", (note + dialog).encode())
