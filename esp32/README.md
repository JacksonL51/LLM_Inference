# Track E (optional): INT4 matrix-vector multiply on ESP32

ESP-IDF project. Same packing format as `int4kit/quant/format.py`.

- Naive C vs optimized inner loop vs ESP-NN / ESP-DSP (ESP32-S3 vector instructions)
- Measure cycles (`esp_cpu_get_cycle_count`), SRAM vs PSRAM, energy if available

Build: `idf.py set-target esp32s3 && idf.py build flash monitor`

## Results

_TBD_
