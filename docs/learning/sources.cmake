# Generate offline source snapshots. Only public examples go into the SDK manual.
set(root "${CMAKE_CURRENT_LIST_DIR}/../..")
set(public sdk/include/LumaSensor.hpp sdk/include/LumaCalibration.hpp sdk/include/LumaMotor.hpp sdk/include/LumaReconstruction.hpp sdk/examples/CMakeLists.txt sdk/examples/main.cpp)
set(internal CMakeLists.txt cmake/msvc_utf8.cmd config/camera.ini config/deploy.cmake main.cpp sdk/client.cpp rpc/wire.hpp rpc/server.hpp rpc/server.cpp
    core/devices.hpp core/engine.hpp core/engine.cpp core/simulator.cpp core/daheng.cpp
    core/motor/rs485.hpp core/motor/rs485.cpp
    core/calibration/calibrator.hpp core/calibration/calibrator.cpp
    core/calibration/service.hpp core/calibration/service.cpp
    core/reconstruction/centerline.hpp core/reconstruction/centerline.cpp
    core/reconstruction/reconstructor.hpp core/reconstruction/reconstructor.cpp
    core/reconstruction/service.hpp core/reconstruction/service.cpp
    ui/window.ui ui/window.hpp ui/window.cpp ui/views.hpp ui/views.cpp ui/icons.qrc
    ui/calibration_dialog.ui ui/calibration_dialog.hpp ui/calibration_dialog.cpp
    ui/motor_dialog.ui ui/motor_dialog.hpp ui/motor_dialog.cpp
    capture_tool/main.cpp capture_tool/recorder.hpp capture_tool/recorder.cpp
    capture_tool/session.hpp capture_tool/session.cpp
    capture_tool/capture_window.ui capture_tool/capture_window.hpp capture_tool/capture_window.cpp
    capture_tool/capture_motor_dialog.hpp capture_tool/capture_motor_dialog.cpp
    tests/smoke.py tests/galaxy_fixture.cpp tests/calibration_scenarios.py tests/calibration_ui.cpp tests/motor_test.cpp tests/reconstruction_test.cpp tests/capture_recorder_test.cpp
    docs/learning/sources.cmake)
set(content "window.sources = {};\n")
foreach(path IN LISTS public internal)
    file(READ "${root}/${path}" code)
    string(REPLACE "\\" "\\\\" code "${code}")
    string(REPLACE "\"" "\\\"" code "${code}")
    string(REPLACE "\n" "\\n" code "${code}")
    string(REPLACE "\t" "\\t" code "${code}")
    string(APPEND content "window.sources[\"${path}\"] = \"${code}\";\n")
    if(path STREQUAL "sdk/examples/main.cpp")
        file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/sources.js" "${content}")
    endif()
endforeach()
file(WRITE "${CMAKE_CURRENT_LIST_DIR}/sources.js" "${content}")
