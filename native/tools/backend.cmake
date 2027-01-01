# Pinned drumform.cpp uses one compute backend with no scheduler. Metal aborts
# the entire host process if it encounters an unsupported op. Preflight each
# new compute graph before dispatch, once per shape, and allow a CPU retry.
# Adapt only generated copies. Updating the dependency invalidates these checks.
function(studio_amend_unit target filename needle replacement)
  get_target_property(dir ${target} SOURCE_DIR)
  get_target_property(sources ${target} SOURCES)
  if("${target}" STREQUAL "drumform_core")
    set(dir "${dir}/src")
  endif()
  set(src "${dir}/${filename}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${src}")
  file(READ "${src}" contents)
  string(FIND "${contents}" "${needle}" matched)
  if(matched LESS 0)
    message(FATAL_ERROR "Check ${target} compatibility with ${filename}")
  endif()
  string(REPLACE "${needle}" "${replacement}" contents "${contents}")
  if("${target}" STREQUAL "drumform_core")
    string(PREPEND contents "#include \"BackendGuard.h\"\n")
  endif()
  set(copy "${CMAKE_CURRENT_BINARY_DIR}/studio-${filename}")
  file(CONFIGURE OUTPUT "${copy}" CONTENT "// Modified for Drumform Studio\n${contents}" @ONLY)
  if(DRUMFORM_TRIM_SOURCE_PATHS)
    if(MSVC)
      file(TO_NATIVE_PATH "${CMAKE_BINARY_DIR}" binary_root)
      set(trim "/d1trimfile:${binary_root}")
    else()
      set(trim "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build")
    endif()
    set_property(SOURCE "${copy}" TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_OPTIONS "${trim}")
  endif()
  list(REMOVE_ITEM sources "${filename}" "${src}")
  list(APPEND sources "${copy}")
  set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
  target_include_directories(${target} PRIVATE "${dir}" "${CMAKE_CURRENT_SOURCE_DIR}/src")
endfunction()

studio_amend_unit(drumform_core nets.cpp "        return *g;" [=[        if (!cpu) {
            const int n = ggml_graph_n_nodes(g->graph);
            for (int i = 0; i < n; ++i) {
                auto* node = ggml_graph_node(g->graph, i);
                if (!ggml_backend_supports_op(backend, node)) {
                    const std::string op = ggml_op_name(node->op);
                    graphs.erase(id);
                    throw studio::UnsupportedOp(op);
                }
            }
        }
        return *g;]=])

# Missing Vulkan loader on Windows must still allow CPU generation and playback.
# Avoid modifying global DLL search paths or environment variables in a DAW.
if(WIN32 AND DRUMFORM_VULKAN)
  studio_amend_unit(ggml ggml-backend-reg.cpp "register_backend(ggml_backend_vk_reg());"
      [=[static HMODULE loader = LoadLibraryExW(L"vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (loader) register_backend(ggml_backend_vk_reg());]=])
endif()
