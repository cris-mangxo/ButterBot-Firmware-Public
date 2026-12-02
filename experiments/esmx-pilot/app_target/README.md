# Perfil es-MX del robot en QEMU

`BB_ESMX_OPTIMIZED_APP=ON` integra en la aplicación del fabricante el perfil
de PocketSphinx con historial paginado, liberación de los resultados de FSG
y marcos cepstrales compartidos. También registra el alcance de D6, la orden
directa y el testigo de rescate. Si la instalación de los activos D6 queda
incompleta, sus confirmaciones acústicas se abstienen. Los demás reconocedores
y el despacho de rutinas conservan sus rutas.

## Compilación de la aplicación

Usa ESP-IDF 5.5.3 y los activos locales ya preparados para CI16, Mantequilla,
el piloto y la voz compacta. Prepara PocketSphinx para Xtensa con el script
del proyecto y los parámetros siguientes.

```bash
bash experiments/esmx-pilot/clock_target/build_pocketsphinx.sh \
  "$pocketsphinx_git" "$vendor_out" esp32s3 \
  --oppose-pool --skip-empty-history --release-fsg-results --paged-fsg-history
```

Configura desde la raíz del firmware. Las rutas de activos y salida son
absolutas. La compilación usa la tabla de particiones del fabricante.

```bash
idf.py -B "$build" -D "SDKCONFIG=$sdkconfig" \
  -D BB_ESMX_PILOT=ON -D BB_ESMX_JOKE_FALLBACK=ON \
  -D BB_ESMX_CLOCK_FALLBACK=ON -D BB_ESMX_CLOCK_ACOUSTIC=ON \
  -D BB_ESMX_BUTTER_ACOUSTIC=ON -D BB_ESMX_BUTTER_APP_EXPERIMENT=ON \
  -D BB_ESMX_COMPACT_VOICE=ON -D BB_ESMX_OPTIMIZED_APP=ON \
  -D "BB_ESMX_ASSETS=$pilot_assets" \
  -D "BB_ESMX_COMPACT_VOICE_ASSETS=$voice_assets" \
  -D "BB_ESMX_BUTTER_ASSETS=$butter_assets" -D "BB_ESMX_CLOCK_PACK=$clock_pack" \
  -D "BB_ESMX_SPHINX_LIBRARY=$vendor_out/build/libpocketsphinx.a" \
  -D "BB_ESMX_SPHINX_INCLUDE=$vendor_out/source/include" \
  -D "BB_ESMX_SPHINX_GENERATED_INCLUDE=$vendor_out/build/include" \
  -D "BB_ESMX_SPHINX_PRIVATE_INCLUDE=$vendor_out/source/src" build
```

## Medición

1. Prepara los dos paneles a partir de las 30 vistas ya verificadas con el
   [generador de vistas selladas](../clock_target/README.md). Guarda la salida
   fuera del checkout. Cada panel preserva juntas las vistas cruda y retenida
   de cada toma y comprueba sus huellas antes de generar el encabezado.

   ```bash
   python3 experiments/esmx-pilot/app_target/prepare_panels.py "$sealed" "$panels"
   ```

2. Compila la aplicación por panel con las opciones anteriores y
   `-D BB_ESMX_QEMU_APP_REPLAY=ON -D "BB_ESMX_QEMU_CASES=$panels/panel-N"`.
   Usa un SDK de prueba con DIO y 16 MiB de flash. Arma cada imagen local
   de 16 MiB con `esptool merge_bin --fill-flash-size 16MB` y todas las
   particiones del `flasher_args.json` de la compilación. Las imágenes de
   prueba incluyen PCM privado y se usan solo en QEMU. La aplicación exige
   un marcador de eFuse sintético antes de arrancar esa variante.

3. Ejecuta QEMU con los dos paneles y conserva el resumen agregado.

   ```bash
   python3 experiments/esmx-pilot/app_target/run_app_replay.py \
     --qemu "$qemu" --output "$run" \
     --panel "$image1" "$panels/panel-1/cases.local.json" \
     --panel "$image2" "$panels/panel-2/cases.local.json"
   ```

El arranque instrumentado monta SPIFFS y carga NVS, ajustes, almacenamiento
IR, generadores de voz y AAC, servicios de estado y el AFE de Espressif.
El AFE permanece activo y procesa cuadros de silencio de un micrófono
virtual. El ensayo comprueba al menos un cuadro por caso. La simulación selecciona el VAD WebRTC de ESP-SR, ya que esta versión de QEMU
interrumpe VADNet en una instrucción vectorial. La aplicación del robot
conserva VADNet. La tarea AFE de WebRTC se ensaya con una pila interna de
12 KiB. La tarea
de inferencia de producción recibe el PCM sellado justo después del punto
de corte, para corroborar las decisiones con las mismas muestras del banco
aislado. El registro mide `recognize()`, el tiempo desde que se señala
la tarea hasta su decisión y el mínimo de PSRAM libre desde que se reserva
el búfer de captura. El script comprueba decisiones y actividad del AFE
por separado del plazo de 3 s de la tarea.

El reloj de QEMU depende del host. Cámara, BLE, motores, energía y
entrada/salida de audio física quedan pendientes de pruebas en el robot.
No publiques las imágenes de prueba, las muestras ni los manifiestos.
