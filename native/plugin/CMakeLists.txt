# Configured into the build tree alongside generated iPlug resources.
iplug_add_plugin(DrumformStudio
  SOURCES "${STUDIO_SRC}/plugin/DrumformStudio.cpp" "${STUDIO_SRC}/plugin/DrumformStudio.h"
          config.h resources/resource.h
  UI WEBVIEW
  LINK studio
  FORMATS APP VST3 AU)
# The app is a zero-input instrument. Never require a microphone, and use
# only system audio APIs. DAW plug-ins always inherit their host's routing.
get_target_property(app_sources iPlug2::APP INTERFACE_SOURCES)
list(FILTER app_sources EXCLUDE REGEX "/IPlugAPP_(host|dialog)[.]cpp$")
set(audio_files "${CMAKE_CURRENT_SOURCE_DIR}/StudioHost.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/StudioDialog.cpp")
list(APPEND app_sources ${audio_files})
if(APPLE)
  set_source_files_properties(${audio_files} PROPERTIES LANGUAGE OBJCXX)
  get_target_property(webview_sources iPlug2::WebView INTERFACE_SOURCES)
  list(FILTER webview_sources EXCLUDE REGEX "/IPlugWebView(_mac|EditorDelegate)[.]mm$")
  set(page "${CMAKE_CURRENT_SOURCE_DIR}/StudioWebView_mac.mm")
  set_source_files_properties("${page}" PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  list(APPEND webview_sources "${page}" "${CMAKE_CURRENT_SOURCE_DIR}/StudioEditor_mac.mm")
  set_property(TARGET iPlug2::WebView PROPERTY INTERFACE_SOURCES "${webview_sources}")
endif()
if(WIN32)
  list(FILTER app_sources EXCLUDE REGEX "/RTAudio/include/.*[.]cpp$")
  get_target_property(app_defs iPlug2::APP INTERFACE_COMPILE_DEFINITIONS)
  list(REMOVE_ITEM app_defs __WINDOWS_ASIO__)
  list(APPEND app_defs __WINDOWS_WASAPI__)
  set_property(TARGET iPlug2::APP PROPERTY INTERFACE_COMPILE_DEFINITIONS "${app_defs}")
  target_link_libraries(DrumformStudio-app PRIVATE avrt.lib)
  get_target_property(webview_sources iPlug2::WebView INTERFACE_SOURCES)
  list(FILTER webview_sources EXCLUDE REGEX "/IPlugWebView_win[.]cpp$")
  list(APPEND webview_sources "${STUDIO_SRC}/plugin/StudioWebView_win.cpp")
  if(MSVC AND DRUMFORM_TRIM_SOURCE_PATHS)
    file(TO_NATIVE_PATH "${CMAKE_BINARY_DIR}" build_root)
    # WIL diagnostics include the full path of their header in the build tree.
    set_source_files_properties("${STUDIO_SRC}/plugin/StudioWebView_win.cpp" PROPERTIES
      COMPILE_OPTIONS "/d1trimfile:${build_root}")
  endif()
  set_property(TARGET iPlug2::WebView PROPERTY INTERFACE_SOURCES "${webview_sources}")
endif()
set_property(TARGET iPlug2::APP PROPERTY INTERFACE_SOURCES "${app_sources}")
# The VST3 implementation is a separate translation unit from config.h.
# Listen to notes without exposing 130 unused controller parameters per channel.
if(TARGET DrumformStudio-vst3)
  target_compile_definitions(DrumformStudio-vst3 PRIVATE VST3_NUM_CC_CHANS=0)
endif()
foreach(target DrumformStudio-app DrumformStudio-vst3 DrumformStudio-au)
  if(TARGET ${target})
    target_include_directories(${target} PRIVATE "${STUDIO_SRC}/plugin")
    studio_link_backend(${target})
    if(MSVC)
      target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>")
    endif()
  endif()
endforeach()
