# Included from CMakeLists.txt when CONFIG_OIDO_FLASH_MODELS is set.
# Downloads the model files (CC BY-NC-SA 4.0 + Lokutor's terms: non-commercial use only) from the public Oído repository at a
# fixed commit, checks their SHA-256, wraps each one as [u32 size][12 zero bytes][file] (what oido_map_partition() and the
# example read), and adds them to `idf.py flash`.
set(OIDO_MODELS_COMMIT "c8d60325ba8bffd4bad65a9ac63c713ee64d1aae")
set(OIDO_MODELS_URL "https://raw.githubusercontent.com/lokutor-ai/oido/${OIDO_MODELS_COMMIT}/models")
set(OIDO_MODELS_DIR "${CMAKE_BINARY_DIR}/oido_models")
idf_build_get_property(python PYTHON)

function(oido_model file sha256 partition)
    set(dst "${OIDO_MODELS_DIR}/${file}")
    set(have "")
    if(EXISTS "${dst}")
        file(SHA256 "${dst}" have)
    endif()
    if(NOT have STREQUAL sha256)
        message(STATUS "Oído: downloading ${file} (CC BY-NC-SA 4.0, non-commercial; see components/oido/README.md)")
        file(DOWNLOAD "${OIDO_MODELS_URL}/${file}" "${dst}" EXPECTED_HASH SHA256=${sha256} TLS_VERIFY ON STATUS st)
        list(GET st 0 code)
        if(NOT code EQUAL 0)
            message(FATAL_ERROR "Oído: could not download ${OIDO_MODELS_URL}/${file}: ${st}")
        endif()
    endif()
    set(img "${OIDO_MODELS_DIR}/${partition}.bin")
    add_custom_command(OUTPUT "${img}"
                       COMMAND ${python} "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tools/oido_image.py" "${dst}" "${img}"
                       DEPENDS "${dst}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/tools/oido_image.py"
                       VERBATIM)
    add_custom_target(oido_image_${partition} ALL DEPENDS "${img}")
    partition_table_get_partition_info(size "--partition-name ${partition}" "size")
    if(NOT size)
        message(FATAL_ERROR "Oído: the partition table has no partition named '${partition}' (see components/oido/README.md)")
    endif()
    esptool_py_flash_to_partition(flash "${partition}" "${img}")
endfunction()

oido_model(oido_v2b.tnm 9e8b40913f532fb44b716a1f882f38b3b21e220713e417899aba32ace8c35066 "${CONFIG_OIDO_MODEL_PARTITION}")
if(CONFIG_OIDO_FLASH_LM)
    oido_model(oido_v2.tlm 8329a4c94992653f6d1592be1d7747f2d3009473767d0d25c81c17a72af91283 "${CONFIG_OIDO_LM_PARTITION}")
endif()
