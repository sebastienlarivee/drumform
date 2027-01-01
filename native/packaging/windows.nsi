Unicode True
RequestExecutionLevel user
ManifestDPIAware true
SetCompressor /SOLID lzma
SetCompressorDictSize 16
!include "MUI2.nsh"
!include "x64.nsh"
!include "LogicLib.nsh"
!include "Sections.nsh"
!ifndef DIST
  !error "Pass /DDIST=path-to-the-packaged-output-directory"
!endif
!define SRC "${DIST}/DrumformStudio-Windows-x64"
!define KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\DrumformStudio"
!ifdef TEST_ROOT
  !define BASE "${TEST_ROOT}"
  OutFile "${DIST}/StudioTestSetup.exe"
!else
  !define BASE "$LOCALAPPDATA\Programs"
  OutFile "${DIST}/DrumformStudio-Windows-Setup.exe"
!endif
!define BUNDLE "${BASE}\Common\VST3\DrumformStudio.vst3"
!define MODULE "${BUNDLE}\Contents\x86_64-win"

Name "Drumform Studio"
Caption "Drumform Studio"
BrandingText "Drumform Studio  /  v1"
InstallDir "${BASE}\Drumform Studio"
VIProductVersion "1.0.0.0"
VIAddVersionKey ProductName "Drumform Studio"
VIAddVersionKey FileDescription "Drumform Studio Setup"
VIAddVersionKey FileVersion "1.0.0"
VIAddVersionKey ProductVersion "1.0.0"
VIAddVersionKey LegalCopyright "Copyright 2027 Sebastien Larivee"
!define MUI_ICON "../../desktop/drumform.ico"
!define MUI_UNICON "../../desktop/drumform.ico"
!define MUI_ABORTWARNING
!define MUI_COMPONENTSPAGE_TEXT_TOP "Choose what to install for your Windows account. Close Drumform Studio and your DAW first. Both versions share the same 304 MiB model, downloaded when you first generate a hit."
!define MUI_COMPONENTSPAGE_NODESC
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TEXT "Open the standalone app from the Start menu or rescan instruments in your DAW. If prompted, choose Download model to generate your first hit."
!define MUI_FINISHPAGE_SHOWREADME "$INSTDIR\Start here.txt"
!define MUI_FINISHPAGE_SHOWREADME_TEXT "Open the quick start guide"
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Section "Standalone app" APP
  SetOutPath "$INSTDIR"
  File "${SRC}/DrumformStudio.exe"
  FileOpen $0 "$INSTDIR\app.installed" w
  FileWrite $0 "Drumform Studio"
  FileClose $0
  !ifndef TEST_ROOT
    CreateShortcut "$SMPROGRAMS\Drumform Studio.lnk" "$INSTDIR\DrumformStudio.exe"
  !endif
SectionEnd

Section "VST3 instrument" VST
  SetOutPath "${MODULE}"
  File "${SRC}/DrumformStudio.vst3/Contents/x86_64-win/DrumformStudio.vst3"
  SetOutPath "$INSTDIR"
  FileOpen $0 "$INSTDIR\vst3.installed" w
  FileWrite $0 "Drumform Studio"
  FileClose $0
SectionEnd

Section -Shared
  SetOutPath "$INSTDIR"
  File "${SRC}/Start here.txt"
  File "${SRC}/Licenses.txt"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  !ifndef TEST_ROOT
    SetRegView 64
    WriteRegStr HKCU "${KEY}" "DisplayName" "Drumform Studio"
    WriteRegStr HKCU "${KEY}" "Publisher" "Sebastien Larivee"
    WriteRegStr HKCU "${KEY}" "DisplayVersion" "1.0.0"
    WriteRegStr HKCU "${KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${KEY}" "UninstallString" '$\"$INSTDIR\Uninstall.exe$\"'
    WriteRegStr HKCU "${KEY}" "QuietUninstallString" '$\"$INSTDIR\Uninstall.exe$\" /S'
    WriteRegStr HKCU "${KEY}" "DisplayIcon" "$INSTDIR\Uninstall.exe"
    WriteRegDWORD HKCU "${KEY}" "NoModify" 1
    WriteRegDWORD HKCU "${KEY}" "NoRepair" 1
  !endif
SectionEnd

Function .onInit
  SetShellVarContext current
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "Drumform Studio requires 64-bit Windows."
    Abort
  ${EndIf}
  System::Call 'kernel32::IsProcessorFeaturePresent(i 40)i.r0'
  ${If} $0 == 0
    MessageBox MB_OK|MB_ICONSTOP "This preview requires a processor with AVX2 support."
    Abort
  ${EndIf}
FunctionEnd

Function .onSelChange
  ${IfNot} ${SectionIsSelected} ${APP}
  ${AndIfNot} ${SectionIsSelected} ${VST}
    !insertmacro SelectSection ${APP}
  ${EndIf}
FunctionEnd

Section "Uninstall"
  SetShellVarContext current
  !ifndef TEST_ROOT
    SetRegView 64
    DeleteRegKey HKCU "${KEY}"
  !endif
  IfFileExists "$INSTDIR\app.installed" 0 doneApp
    !ifndef TEST_ROOT
      Delete "$SMPROGRAMS\Drumform Studio.lnk"
    !endif
    Delete "$INSTDIR\DrumformStudio.exe"
    Delete "$INSTDIR\app.installed"
  doneApp:
  IfFileExists "$INSTDIR\vst3.installed" 0 doneVst
    Delete "${MODULE}\DrumformStudio.vst3"
    RMDir "${MODULE}"
    RMDir "${BUNDLE}\Contents"
    RMDir "${BUNDLE}"
    Delete "$INSTDIR\vst3.installed"
  doneVst:
  Delete "$INSTDIR\Start here.txt"
  Delete "$INSTDIR\Licenses.txt"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
