# Medición aislada de la búsqueda CI32 para D6

Este proyecto separado de ESP-IDF mide el costo de una búsqueda de turno completo. Reutiliza el sistema de archivos en memoria de Hora y la biblioteca PocketSphinx del banco Xtensa. Compara, para cada PCM, la hipótesis de esta etapa con una salida de referencia obtenida en escritorio usando el mismo modelo, léxico y gramática. El resultado de la búsqueda puede ser parcial. El arnés mide esa salida y su costo. La decisión de D6 se valida por separado con la guarda original, el ancla CI16, la evidencia de cola y el margen de negación.

## Entradas locales

- Compila PocketSphinx para Xtensa con el script de [Clock Target](../clock_target/README.md), perfil `esp32s3 --oppose-pool --skip-empty-history`.
- Desde los parámetros acústicos CI32 de 90 estados, 32 gaussianas y 39 dimensiones, prepara `ClockModelAssets.h` con [clock_model_pack.py](../clock_model_pack.py). Usa el léxico de la gramática bajo análisis. El preparador compara los códigos de ocho bits y su reconstrucción con los archivos de referencia en flotante.
- Genera `Ci32Cases.h` en el mismo directorio. Usa el espacio de nombres `EsMx::Pilot::Ci32Target`. Declara `ModelHashes` con pares `path` y `sha256` para las ocho rutas de [ClockModelVfs.cpp](../../../main/src/Audio/EsMxPilot/ClockModelVfs.cpp) con prefijo `/bbclock`. Declara `Grammar` y su `GrammarSha`.
- Declara un arreglo `Cases` de estructuras con `const char* name`, `std::span<const int16_t> samples` y `const char* expected`. Usa nombres sin espacios y PCM mono de 16 kHz. Genera `expected` con un decodificador de escritorio que ejecuta solo `Grammar` sobre el modelo reconstruido desde los mismos códigos de ocho bits que se empaquetan. La cadena vacía corresponde a una hipótesis ausente. Calcula `CasesSha` sobre el nombre, el PCM y el texto esperado de cada caso en orden. Antecede cada bloque de datos con un entero de cuatro bytes little-endian que contiene su tamaño. Usa UTF-8 para el texto y PCM de 16 bits little-endian.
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

Usa la imagen local en QEMU para ESP32-S3 con 8 MiB de PSRAM octal, SPI en modo de arranque `0x04` y un archivo de eFuses emulado en blanco, según la guía de [Clock Target](../clock_target/README.md). El arnés registra el tiempo de montaje, coteja las huellas de los ocho archivos, la gramática y los casos, y mide el tiempo de preparación del decodificador. Reporta memoria libre, bloques contiguos y el mínimo registrado. Cada `BB_CI32_CASE` informa muestras, tramas, microsegundos y si la hipótesis coincide. En caso de diferencia, guarda las huellas del texto observado y el esperado. `BB_CI32_DONE <casos> <discrepancias>` distingue la terminación de una coincidencia completa. Guarda esos resultados junto con el SHA de la imagen. Las medidas corresponden a una configuración emulada con un solo modelo. La latencia física y el efecto de la coexistencia con CI16 y los servicios del robot requieren mediciones propias.

## Medición opcional de la cola

Con `-DBB_ESMX_CI32_TAIL_BENCH=ON`, agrega `TailTargetCases.h` al directorio de entradas. Declara `TailCases` en `EsMx::Pilot::Ci32Target` con los campos `name`, `samples`, `qualifierEndFrame` y `expectedFrames`. Referencia el PCM ya sellado de `Ci32Cases.h` y fija el final del calificador obtenido por el localizador CI16 en escritorio. `BB_TAIL_CASE` imprime muestras, tramas calculadas y esperadas, y microsegundos de la búsqueda de actividad. Este perfil recibe los índices como datos de prueba. La decisión de D6 y la detección de la palabra quedan fuera de esta medición.

## Comprobación opcional del puntaje

Con `-DBB_ESMX_CI32_SCORE_BENCH=ON`, proporciona `TailScoreCases.h` con un arreglo `TailScoreCases` en `EsMx::Pilot::Ci32Target`. Cada caso contiene los parámetros `ScoreParameters`, las cuatro entradas `FeaturesQ12` y un resultado `expected` de tipo `ScoreBound`. El arnés prueba la aritmética del veto sobre variables extraídas previamente y genera `BB_SCORE_DONE <casos> <desacuerdos> <microsegundos>`.

Redondea los pesos al entero Q20 más cercano y las variables al entero Q12 más cercano. Representa el sesgo en Q32 por redondeo al más cercano y el umbral en Q32 por redondeo hacia arriba. El cálculo resta una cota superior del error de esos redondeos antes de comparar con el umbral. El módulo acepta magnitudes de hasta 64 para las variables, sesgo y umbral, y hasta 4 para los pesos. Una entrada fuera de rango se abstiene. Las etapas que extraen las variables y convierten unidades se prueban por separado.
