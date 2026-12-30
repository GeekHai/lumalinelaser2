# Only seed a new installation. The active file belongs to the operator.
if(NOT EXISTS "${camera_dir}/camera.ini")
    file(MAKE_DIRECTORY "${camera_dir}")
    configure_file("${CMAKE_CURRENT_LIST_DIR}/camera.ini" "${camera_dir}/camera.ini" COPYONLY)
endif()
