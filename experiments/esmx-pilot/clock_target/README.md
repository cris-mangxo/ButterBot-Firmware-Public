# Hora acústica en C++ y ESP32-S3

El perfil opcional `BB_ESMX_CLOCK_ACOUSTIC` conserva los reconocedores previos.
Solo intenta «qué hora es» después de `NoMatch` y de que el respaldo
fonético se abstenga. El binario normal conserva el perfil anterior.

## Preparación local

1. Usa PocketSphinx 5.0.4 de cmusphinx y prepara dos directorios nuevos con
   `build_pocketsphinx.sh CHECKOUT NUEVO_DIRECTORIO host` y
   `build_pocketsphinx.sh CHECKOUT NUEVO_DIRECTORIO esp32s3` con ESP-IDF 5.5.3
   ya cargado. El script extrae el commit fijado y aplica el parche exclusivamente
   a la copia Xtensa.
2. Usa el modelo, el diccionario y los informes de la investigación CIEMPIESS.
   El modelo de 90 estados y 16 gaussianas por estado usa las tablas de ocho bits
   verificadas. Ejecuta `../clock_model_pack.py` con los informes de huellas
   para crear localmente `ClockModelAssets.h`. Conserva los activos
   CIEMPIESS y las grabaciones en directorios fuera de Git.
3. Ejecuta `prepare_cases.py` con el panel Heroico y el informe acústico para
   crear `ClockTargetCases.h` en un directorio local. Compara los valores
   esperados del arnés contra el registro de referencia antes de evaluar un
   banco nuevo.

## Recorrido en Mac

Usa los comandos `../build_host.sh` y `../routine_host.sh` de la manera habitual.
Activa `BB_ESMX_JOKE_FALLBACK=1`, `BB_ESMX_CLOCK_FALLBACK=1` y
`BB_ESMX_CLOCK_ACOUSTIC=1`. Indica los directorios `source/include` y
`build/include` de PocketSphinx en `BB_ESMX_SPHINX_INCLUDE` y
`BB_ESMX_SPHINX_GENERATED_INCLUDE`. Pasa el archivo
`build/libpocketsphinx.a` en `BB_ESMX_SPHINX_LIBRARY`. Al ejecutar los
binarios, `BB_ESMX_CLOCK_ACOUSTIC_DIR` apunta a los siete archivos acústicos
expandidos y a `clock.dict`. El arnés de rutinas puede conservar su ejecutable
con `BB_ROUTINE_HOST_EXECUTABLE_OUT` para repetir el panel.

`../clock_acoustic_replay.py` valida el panel Heroico, el PCM retenido, el
despacho original, las tramas AAC y el histórico. Una salida de etiqueta
numérica se verifica por separado del arnés de rutina. El arnés de rutina
recibe PCM y llama al mismo reconocedor C++ antes de iniciar la rutina.
`../clock_acoustic_controls.py` comprueba controles adicionales crudos.
Las frases del panel Heroico ya eran conocidas al diseñar la gramática.

## Compilación y emulación

Los argumentos comunes de CMake son `BB_ESMX_ASSETS`, la tríada
`BB_ESMX_SPHINX_LIBRARY`, `BB_ESMX_SPHINX_INCLUDE` y
`BB_ESMX_SPHINX_GENERATED_INCLUDE`, y `BB_ESMX_CLOCK_PACK` con el
directorio de `ClockModelAssets.h`. Usa la biblioteca para ESP32-S3.

- En el firmware completo activa las opciones CMake `BB_ESMX_PILOT`,
  `BB_ESMX_JOKE_FALLBACK`, `BB_ESMX_CLOCK_FALLBACK` y
  `BB_ESMX_CLOCK_ACOUSTIC`. Usa la configuración del candidato optimizado
  por tamaño.
- En este arnés indica también `BB_ESMX_CLOCK_TARGET_CASES` con la
  cabecera de muestras. Usa `IDF_TARGET=esp32s3` y un directorio de build
  y archivo SDK separados. El proyecto configura PSRAM octal y una pila
  de 8 KiB.
- Genera un archivo de imagen de 4 MiB para QEMU desde los binarios con
  `esptool merge_bin`. En el emulador usa `-M esp32s3 -m 8M` y
  `-global driver=ssi_psram,property=is_octal,value=true`. El informe
  requiere `BB_CLOCK_MODEL_OK`, siete resultados y `BB_CLOCK_PASS`.
  Registra calentamiento, tiempos por turno y memoria. [PSRAM octal en QEMU](https://github.com/espressif/esp-toolchain-docs/blob/main/qemu/esp32s3/README.md#enabling-octal-psram).

El directorio virtual contiene únicamente los activos de Hora en lectura.
El emulador verifica que los bytes reconstruidos sean los mismos que en
escritorio. El decodificador calienta en una tarea independiente y la
escucha solo lo consulta si está listo. El enlace y la emulación tienen
un alcance de escritorio. La latencia junto con el resto de servicios
y el margen de memoria durante el funcionamiento físico quedan por medir.

## Banco conjunto de D6 y Mantequilla

Desde un checkout limpio del commit de PocketSphinx fijado por el
compilador, crea la variante aislada para Xtensa usando el entorno ESP-IDF
ya cargado.

```bash
bash experiments/esmx-pilot/clock_target/build_pocketsphinx.sh \
  "$pocketsphinx_git" "$vendor_out" esp32s3 --oppose-pool --skip-empty-history
```

En el arnés, configura `BB_ESMX_D6_SCOPE_BENCH=ON`,
`BB_ESMX_BUTTER_ACOUSTIC=ON`, `BB_ESMX_BUTTER_WEAK_CONFLICT=ON`,
`BB_ESMX_BUTTER_CEPSTRA=ON` y `BB_ESMX_EXPECT_OPPOSING_POOL=ON`.
Usa los tres caminos de biblioteca y encabezados del mismo directorio
que produjo el script. `BB_ESMX_SPHINX_PRIVATE_INCLUDE` debe apuntar a
`$vendor_out/source/src`. El archivo `ClockTargetCases.h` se genera con
el mismo preparador de casos de Mantequilla y un manifiesto local de
las intenciones y disposiciones de referencia. La configuración de
ESP32-S3, el banco CI16 y los recursos de Mantequilla se fijan por
separado. El SDK reproduce una imagen de emulación, con archivos de
salida exclusivos del arnés.

Antes de comparar tiempos, comprueba `BB_D6_INSTALLED 1`,
`BB_BUTTER_POOL active=1` y que la orden afirmativa de Mantequilla
registre `BB_BUTTER_CEPSTRA used=1`. El arnés falla si la extracción falla o una orden de Mantequilla esperada no usa las cepstras. Ese marcador se imprime al salir del cronómetro. `BB_ESMX_D6_BENCH_TRACE` se activa por separado para comparar puntajes con la Mac. Conserva las decisiones de Hora,
Chiste y los vetos D6 y de Dato curioso. El plazo se aplica a cada
turno, con el calentamiento registrado aparte. Estas opciones solo se
compilan en el arnés aislado. El resultado describe QEMU y requiere
sus propias comprobaciones con los servicios reales del robot.

## Repetición de la corrección de Mantequilla y D6

Conserva las opciones del banco conjunto y añade `BB_ESMX_D6_FULL_BENCH=ON`.
Esta opción activa el D6 directo, la confirmación estricta de un D6 que
falló el banco de frases y el testigo de rescate. El arnés verifica las
huellas de ambos KWS desde CMake y exige que los dos se instalen al
calentar. Las opciones nuevas se definen solo en el proyecto aislado.

Con Python 3.10 o posterior, `sealed_replay_cases.py` toma directorios locales con
`panel.local.json`, `receipt.local.json` y los WAV sellados por el
verificador de Mac. Coteja las huellas, reproduce la retención de
PCM, comprueba la cobertura de la retractación y genera `ClockTargetCases.h`,
`cases.local.json` y las huellas de cada PCM en `pcm.local.json`. Congela las
etiquetas antes de ejecutar el reconocedor de escritorio.

```bash
python3 experiments/esmx-pilot/clock_target/sealed_replay_cases.py \
  --host-source-sha "$host_sha" --recognizer "$recognizer" --capture "$capture" \
  --model "$model" --panel hist "$historical_panel" --panel new "$new_panel" \
  --output "$fixtures"
```

Mantén los manifiestos, la compilación y la imagen fuera del repositorio.
La imagen contiene las grabaciones en PCM.

Para un panel grande, selecciona `CONFIG_PARTITION_TABLE_CUSTOM=y` y
`CONFIG_PARTITION_TABLE_CUSTOM_FILENAME="partitions-replay.csv"` en el
SDK del arnés. La partición de 3 MiB aloja las muestras del banco en
la imagen de 4 MiB de QEMU. El tamaño del arnés con muestras se registra
por separado del tamaño del firmware del robot.

Genera la imagen como en el banco conjunto y repítela en directorios
de salida nuevos. El comando conserva el registro local y emite un
recibo de decisiones, tiempos y memoria. Los tiempos corresponden a
`recognize()` sobre el PCM. La comprobación posterior de la disposición
corre fuera del intervalo medido. La opción D6 completa registra además
el mínimo de memoria interna y PSRAM libre durante cada inferencia.
Los tiempos con el reloj de QEMU dependen del host. El presupuesto del
arnés es una observación de esa corrida, previa a una medición física.

```bash
python3 experiments/esmx-pilot/clock_target/run_replay.py \
  --qemu "$qemu" --image "$image" --cases "$cases" --output "$run_dir" --full-profile
```

### Perfil de rendimiento

Para comparar con el perfil conjunto anterior, reconstruye PocketSphinx
con `--oppose-pool --skip-empty-history --release-fsg-results` para
`esp32s3`. Ese perfil compila la biblioteca con `-O2` y libera la
hipótesis, el grafo y los historiales FSG una vez consumidos. Activa
`BB_ESMX_RELEASE_FSG_RESULTS=ON` solo en el arnés y enlaza la biblioteca
que incluye esa función. Conserva el modelo CI16, sus diccionarios y el
mismo orden de casos al comparar.

Mantequilla mantiene la evidencia fonética y los vetos acústicos.
Con CMN por turno, AGC desactivado y sin funciones que mantengan estado,
descarta una orden inviable antes de buscar oposición. La ruta de
conflicto débil también descarta primero con el modelo fonético porque
solo admite una orden completa. La ruta de cortesía confirma el prefijo
y reutiliza la evidencia fonética del turno completo para la negación
cuando ya se obtuvo durante el respaldo de Chiste. Al obtener las
cepstras, la copia de PCM con relleno deja de formar parte del conjunto
de trabajo de las dos búsquedas FSG.

Ejecuta las imágenes en serie con el mismo QEMU y registra también las
corridas que exceden el presupuesto. Usa la latencia como medición
comparativa del emulador y conserva aparte el mínimo de PSRAM por
inferencia. La captura física y los servicios del robot quedan fuera.

### Historial FSG paginado

Para reproducir la variante paginada, agrega `--paged-fsg-history` al
comando de PocketSphinx que termina en `--release-fsg-results`. Conserva
`BB_ESMX_RELEASE_FSG_RESULTS=ON` en el arnés. Los historiales confirmados
se copian en páginas de 256 entradas y sus índices se asignan en el
mismo orden. Los candidatos pendientes comparten un bloque reutilizable
para el nodo y su entrada. El índice de celdas activas recorre solo las
listas pobladas en orden de estado y teléfono. Cada búsqueda devuelve las páginas al
consumir el resultado. Las pausas, puntajes, transiciones, umbrales y
vetos mantienen las reglas del banco de referencia.

Construye y compara con los mismos PCM y ejecuta tres veces en serie
con `run_replay.py --full-profile`. Registra el peor tiempo, todos los
excedentes y el mínimo de PSRAM. Los tiempos son del reloj de QEMU y el
resultado corresponde al arnés aislado.

El control de escritorio `test_paged_history.c` enlaza con las bibliotecas
nativas construidas desde la fuente fijada, con y sin el parche. Usa los
encabezados públicos, `src` y el directorio de encabezados generados por
CMake. Comprueba el orden de IDs, la poda, el cruce de páginas, el
crecimiento de la tabla y el reinicio con la misma gramática.

Con `BB_ESMX_BUTTER_SHARED_FRONTEND=ON`, las búsquedas de palabras clave
y gramáticas comparten los marcos acústicos completos previos al
relleno. Se vuelve a calcular el último marco parcial sobre la señal
cruda con su estado de preénfasis. Cada búsqueda conserva su longitud y
normaliza sus propios marcos. Si la captura compartida no aplica, el
arnés usa las dos capturas anteriores. La opción se limita al arnés
conjunto con cepstras.

El control nativo `butter_acoustic/test_shared_cepstra.c`, compilado con
`BB_ESMX_BUTTER_SHARED_FRONTEND`, compara flotantes crudos y con relleno
contra capturas independientes. Recibe la carpeta del modelo y su
diccionario. Usa PCM mono de 16 bits en la entrada estándar. Una
entrada vacía ejecuta señales sintéticas con límites de marco y la
duración máxima.

En una abstención elegible para los respaldos, Hora recibe la vista cruda
del mismo objeto de captura que Mantequilla. Se conserva la precedencia
de Hora. Si Mantequilla también se abstiene, el objeto ya se liberó al
llegar a D6. La ruta de conflicto débil sigue preparando su propia
captura y la captura compartida conserva el PCM original para los vetos.
