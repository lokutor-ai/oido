#!/bin/sh
# Copies the engine from components/oido into the Arduino library (src/ is flat). Each C file gets the compiler options that
# ESP-IDF's CMakeLists.txt passes (-O2, no fused multiply-add), as a pragma, because Arduino has no per-library flags.
set -e
here=$(cd "$(dirname "$0")" && pwd); comp="$here/../components/oido"; dst="$here/LokutorOido/src"
for f in oido.c oido_esp.c tinyasr.c kernels.c tinyasr_lm.c tasr_nemo.c tasr_seg.c; do
    { echo '#pragma GCC optimize ("O2", "fp-contract=off")   /* added by arduino/sync_from_component.sh */'
      echo '#include "sdkconfig.h"                             /* CONFIG_IDF_TARGET_ESP32S3: the SIMD kernels */'
      cat "$comp/$f"; } > "$dst/$f"
done
cp "$comp/kernels.h" "$comp/tasr_math.h" "$comp/tinyasr_lm.h" "$comp"/include/*.h "$dst/"
cp "$comp/tools/oido_image.py" "$here/LokutorOido/tools/"
cp "$comp/LICENSE" "$here/LokutorOido/LICENSE"
