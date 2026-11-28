# Medición aislada de la búsqueda CI32 para D6

Este proyecto separado de ESP-IDF mide el costo de una búsqueda de turno completo. Reutiliza el sistema de archivos en memoria de Hora y la biblioteca PocketSphinx del banco Xtensa. Compara, para cada PCM, la hipótesis de esta etapa con una salida de referencia obtenida en escritorio usando el mismo modelo, léxico y gramática. El resultado de la búsqueda puede ser parcial. El arnés mide esa salida y su costo. La decisión de D6 se valida por separado con la guarda original, el ancla CI16, la evidencia de cola y el margen de negación.

## Entradas locales

- Compila PocketSphinx para Xtensa con el script de [Clock Target](../clock_target/README.md), perfil `esp32s3 --oppose-pool --skip-empty-history`.
- Desde los parámetros acústicos CI32 de 90 estados, 32 gaussianas y 39 dimensiones, prepara `ClockModelAssets.h` con [clock_model_pack.py](../clock_model_pack.py). Usa el léxico de la gramática bajo análisis. El preparador compara los códigos de ocho bits y su reconstrucción con los archivos de referencia en flotante.
- Genera `Ci32Cases.h` en el mismo directorio. Usa el espacio de nombres `EsMx::Pilot::Ci32Target`. Declara las cadenas `MeansSha`, `VariancesSha`, `DictionarySha` y `Grammar`. Declara un arreglo `Cases` de estructuras con `const char* name`, `std::span<const int16_t> samples` y `const char* expected`. Usa nombres sin espacios y PCM mono de 16 kHz. Genera `expected` comparando las hipótesis del decodificador de escritorio que ejecuta solo `Grammar`. La cadena vacía corresponde a una hipótesis ausente.
- Conserva el manifiesto local con procedencia y huellas de las entradas. Los encabezados generados, las muestras, las imágenes y el modelo se guardan fuera de Git.

## Construcción

Con el entorno de ESP-IDF 5.5.3 cargado en Bash, usa un directorio de resultados separado y las rutas del mismo checkout de PocketSphinx que produjo la biblioteca Xtensa.

```bash
export IDF_COMPONENT_MANAGER=0
idf.py -C experiments/esmx-pilot/d6_ci32_target \
  -B "$run/build" -DIDF_TARGET=esp32s3 -DSDKCONFIG="$run/sdkconfig" \
  -DBB_ESMX_CI32_INPUTS="$run/inputs" \
  -DBB_ESMX_SPHINX_INCLUDE="$vendor/source/include" \
  -DBB_ESMX_SPHINX_GENERATED_INCLUDE="$vendor/build/include" \
  -DBB_ESMX_SPHINX_LIBRARY="$vendor/build/libpocketsphinx.a" build

python -m esptool --chip esp32s3 merge_bin --flash_size 4MB --fill-flash-size 4MB \
  -o "$run/emulator.img" 0x0 "$run/build/bootloader/bootloader.bin" \
  0x8000 "$run/build/partition_table/partition-table.bin" \
  0x10000 "$run/build/bb_d6_ci32_target.bin"
```

Usa la imagen local en QEMU para ESP32-S3 con 8 MiB de PSRAM octal, SPI en modo de arranque `0x04` y un archivo de eFuses emulado en blanco, según la guía de [Clock Target](../clock_target/README.md). El arnés valida las huellas reconstruidas del modelo y del diccionario, marca el tiempo de preparación, informa la memoria libre, los bloques contiguos y el mínimo registrado. Cada `BB_CI32_CASE` informa muestras, tramas, microsegundos y si la hipótesis coincide. `BB_CI32_DONE <casos> <discrepancias>` distingue la terminación de una coincidencia completa. Conserva las discrepancias y los tiempos junto con el SHA de la imagen. La configuración activa contiene un único modelo. El efecto de la coexistencia con CI16 y de los servicios del robot necesita otras mediciones.
