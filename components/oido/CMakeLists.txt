# Oído: on-device speech recognition for the ESP32-S3 (engine + oido.h API).
# Code: GPL-3.0-or-later. The model files are NOT part of this component; see README.md ("Models") and Kconfig OIDO_FLASH_MODELS.
idf_component_register(SRCS "oido.c" "oido_esp.c" "tinyasr.c" "kernels.c" "tinyasr_lm.c" "tasr_nemo.c" "tasr_seg.c"
                       INCLUDE_DIRS "include"
                       PRIV_INCLUDE_DIRS "."
                       PRIV_REQUIRES esp_timer heap esp_partition spi_flash)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -ffp-contract=off -Wno-unused-function -Wno-empty-body)

if(CONFIG_OIDO_FLASH_MODELS AND NOT CMAKE_BUILD_EARLY_EXPANSION)
    include(${CMAKE_CURRENT_LIST_DIR}/oido_models.cmake)
endif()
