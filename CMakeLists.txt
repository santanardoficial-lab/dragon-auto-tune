cmake_minimum_required(VERSION 3.22)
project(DragonAutoTune VERSION 1.0.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(DAT COMPANY_NAME "Dragon" PRODUCT_NAME "DragonAutoTune"
    PLUGIN_MANUFACTURER_CODE Drgn PLUGIN_CODE Datn FORMATS VST3 Standalone
    NEEDS_MIDI_INPUT TRUE VST3_CATEGORIES Fx "Pitch Shift")
juce_add_binary_data(DATData SOURCES Assets/bg.png)
target_sources(DAT PRIVATE Source/Plugin.cpp)
target_compile_definitions(DAT PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_MODAL_LOOPS_PERMITTED=0)
target_link_libraries(DAT PRIVATE DATData juce::juce_audio_utils juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)
