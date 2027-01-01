#pragma once
#define PLUG_NAME "Drumform Studio"
#define PLUG_MFR "Sebastien Larivee"
#define PLUG_VERSION_HEX 0x00010000
#define PLUG_VERSION_STR "1.0.0"
#define PLUG_UNIQUE_ID 'DfS1'
#define PLUG_MFR_ID 'SLrv'
#define PLUG_URL_STR "https://github.com/sebastienlarivee/drumform"
#define PLUG_EMAIL_STR ""
#define PLUG_COPYRIGHT_STR "Copyright 2027 Sebastien Larivee"
#define PLUG_CLASS_NAME DrumformStudio

#define BUNDLE_NAME "DrumformStudio"
#define BUNDLE_MFR "sebastienlarivee"
#define BUNDLE_DOMAIN "com"
#define SHARED_RESOURCES_SUBPATH "DrumformStudio"

#define PLUG_CHANNEL_IO "0-2"
#define PLUG_LATENCY 0
#define PLUG_TYPE 1
#define PLUG_DOES_MIDI_IN 1
#define PLUG_DOES_MIDI_OUT 0
#define PLUG_DOES_MPE 0
#define PLUG_DOES_STATE_CHUNKS 1
#define PLUG_HAS_UI 1
#define PLUG_WIDTH 1024
#define PLUG_HEIGHT 694
#define PLUG_MIN_WIDTH 760
#define PLUG_MIN_HEIGHT 580
#define PLUG_MAX_WIDTH 1920
#define PLUG_MAX_HEIGHT 1250
#define PLUG_FPS 60
#define PLUG_SHARED_RESOURCES 0
#define PLUG_HOST_RESIZE 1
#define VST3_SUBCATEGORY "Instrument|Drum"

#define AUV2_ENTRY DrumformStudio_Entry
#define AUV2_ENTRY_STR "DrumformStudio_Entry"
#define AUV2_FACTORY DrumformStudio_Factory
#define AUV2_VIEW_CLASS DrumformStudio_View
#define AUV2_VIEW_CLASS_STR "DrumformStudio_View"

#define APP_NUM_CHANNELS 2
#define APP_N_VECTOR_WAIT 0
#define APP_MULT 1
#define APP_COPY_AUV3 0
#define APP_SIGNAL_VECTOR_SIZE 64
