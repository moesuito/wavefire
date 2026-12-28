# The models a build contains. Adding a model is one word in WAVEFIRE_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace wavefire::models::<arch>, with make_adapter()), gated by
# `if(WAVEFIRE_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(WAVEFIRE_BUILTIN_MODELS qwen4exp museglimmer)

# WAVEFIRE_MODELS is required, with no default: a configure that leaves it out stops and says how to set it. "all" follows
# WAVEFIRE_BUILTIN_MODELS, so a build folder picks up a model added later. The cache keeps the word, not the list: a list
# would stay in the folder and leave every newer model out. A folder that already holds a value keeps it.
set(WAVEFIRE_MODELS "" CACHE STRING
    "Models to build (required): all, or a semicolon list from: ${WAVEFIRE_BUILTIN_MODELS}")
string(REPLACE ";" ", " _wavefire_valid "${WAVEFIRE_BUILTIN_MODELS}")
if(NOT WAVEFIRE_MODELS)
  message(FATAL_ERROR "WAVEFIRE_MODELS is not set: pass -DWAVEFIRE_MODELS=all to build every model, or a semicolon list "
                      "from: ${_wavefire_valid} (quote the list, as in \"-DWAVEFIRE_MODELS=qwen4exp;museglimmer\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(WAVEFIRE_MODELS STREQUAL "all")
  set(WAVEFIRE_MODELS ${WAVEFIRE_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES WAVEFIRE_MODELS)
foreach(_m IN LISTS WAVEFIRE_MODELS)
  if(NOT _m IN_LIST WAVEFIRE_BUILTIN_MODELS)
    message(FATAL_ERROR "WAVEFIRE_MODELS names '${_m}', which is not a Wavefire model. Valid: all, ${_wavefire_valid}")
  endif()
endforeach()

foreach(_m IN LISTS WAVEFIRE_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST WAVEFIRE_MODELS)
    set(WAVEFIRE_MODEL_${_up} ON)
  else()
    set(WAVEFIRE_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "wavefire: models ${WAVEFIRE_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_wavefire_registrations "")
foreach(_m IN LISTS WAVEFIRE_MODELS)
  string(APPEND _wavefire_registrations "WAVEFIRE_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_wavefire_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _wavefire_known "${WAVEFIRE_BUILTIN_MODELS}")
string(REPLACE ";" "," _wavefire_built "${WAVEFIRE_MODELS}")
