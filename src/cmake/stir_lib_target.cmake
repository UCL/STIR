#
#
# Copyright 2011-07-01 - 2013 Kris Thielemans
# Copyright 2016, 2019, 2020, 2025 University College London

# This file is part of STIR.
#
# SPDX-License-Identifier: Apache-2.0
#
# See STIR/LICENSE.txt for details

# cmake helper file, to be included by CMakeLists.txt files that
# set ${dir} to the target-name of the library and ${dir_LIB_SOURCES}
# to its sources

add_library(${dir} ${${dir_LIB_SOURCES}})
set_target_properties(${dir} PROPERTIES
     VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
target_include_directories(${dir} PUBLIC 
  $<BUILD_INTERFACE:${STIR_INCLUDE_DIR}>
  $<INSTALL_INTERFACE:${STIR_INCLUDE_INSTALL_DIR}>)

# make sure that if you use STIR, the compiler will be set to what was set via UseCXX
target_compile_features(${dir} PUBLIC cxx_std_${CMAKE_CXX_STANDARD})
target_include_directories(${dir} PUBLIC ${Boost_INCLUDE_DIR})
if (FMT_INCLUDE_DIRS) # used by stir::format if std::format doesn't work
  # currently no stir::format in .h, such that we can make this PRIVATE
  # (although it probably doesn't matter)
  target_include_directories(${dir} PRIVATE ${FMT_INCLUDE_DIRS})
endif()

SET_PROPERTY(TARGET ${dir} PROPERTY FOLDER "Libs")

install(TARGETS ${dir} EXPORT STIRTargets DESTINATION lib)
