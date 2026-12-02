# Minimal Boost CONFIG package for Loongnix's installed Boost 1.81 libraries.
set(Boost_FOUND TRUE)
set(Boost_VERSION 108100)
set(Boost_INCLUDE_DIRS "/usr/include")
set(Boost_LIBRARY_DIRS "/usr/lib64")
set(Boost_python311_FOUND TRUE)
set(Boost_numpy311_FOUND TRUE)

if(NOT TARGET Boost::headers)
  add_library(Boost::headers INTERFACE IMPORTED)
  set_target_properties(Boost::headers PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "/usr/include")
endif()
if(NOT TARGET Boost::boost)
  add_library(Boost::boost INTERFACE IMPORTED)
  set_target_properties(Boost::boost PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "/usr/include")
endif()
if(NOT TARGET Boost::python311)
  add_library(Boost::python311 SHARED IMPORTED)
  set_target_properties(Boost::python311 PROPERTIES
    IMPORTED_LOCATION "/usr/lib64/libboost_python311.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include"
    INTERFACE_LINK_LIBRARIES "Boost::headers")
endif()
if(NOT TARGET Boost::numpy311)
  add_library(Boost::numpy311 SHARED IMPORTED)
  set_target_properties(Boost::numpy311 PROPERTIES
    IMPORTED_LOCATION "/usr/lib64/libboost_numpy311.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include"
    INTERFACE_LINK_LIBRARIES "Boost::headers")
endif()
