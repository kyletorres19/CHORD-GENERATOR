cmake_minimum_required(VERSION 3.22)
set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64" CACHE STRING "")
project(ChordGen VERSION 1.0.0)
set(CMAKE_CXX_STANDARD 17)
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(ChordGen PLUGIN_MANUFACTURER_CODE Chgn PLUGIN_CODE Cg01
  FORMATS VST3 Standalone IS_SYNTH TRUE NEEDS_MIDI_INPUT FALSE
  NEEDS_MIDI_OUTPUT TRUE PRODUCT_NAME "ChordGen")
target_sources(ChordGen PRIVATE Source/Plugin.cpp)
juce_add_binary_data(ChordGenFonts SOURCES Fonts/Coolvetica_Rg.otf
  Drums/kick.wav Drums/snare.wav Drums/closehh.wav)
set_target_properties(ChordGenFonts PROPERTIES POSITION_INDEPENDENT_CODE TRUE)
target_compile_definitions(ChordGen PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(ChordGen PRIVATE ChordGenFonts juce::juce_audio_utils PUBLIC juce::juce_recommended_config_flags)
