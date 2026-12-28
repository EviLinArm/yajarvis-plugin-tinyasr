# Сборка и проверка

Для сборки на Windows нужны PowerShell, Python 3.11 или новее, Git, Rust с целями Windows и `aarch64-unknown-linux-musl`, Zig и `cargo-zigbuild`. Проверенный набор для сборки плагина — Rust 1.97.1, Zig 0.17.1 и cargo-zigbuild 0.25.1.

## SDK

`sdk-pin.json` фиксирует [ревизию SDK `367dc41`](https://github.com/EviLinArm/YaJarvis/commit/367dc41467cc3a6fb6d0d6ec65fd872eb99db0ac) для Classic Streaming STT v1. Сборка получает эту ревизию через Git и извлекает только `jarvis/plugin-sdk` и лицензию. `.sdk/` содержит сгенерированные файлы.

Для сборки без сети с ZIP-экспортом этой ревизии SDK используйте `-SdkArchive` и его SHA-256 через `-SdkArchiveSha256`.

## Сборка пакета

```powershell
rustup target add aarch64-unknown-linux-musl
.\Build.ps1
```

Если Zig расположен вне `PATH`, передайте `-ZigDirectory` с путём к каталогу `zig.exe`. Сборка создаёт `dist/tinyasr-classic-arm64.zip` и проверяет, что в нём статический AArch64 ELF без пользовательских путей машины сборки. В ZIP входят манифест и исполняемый файл. Веса скачиваются отдельно.

## Проверка на ПК

```powershell
.\Get-Models.ps1
python tools/test-provider.py target/release/tinyasr-classic.exe model-cache
```

Проверка использует синтетическую тишину и охватывает потоковый PCM, WAV, отмену сессии, применение настроек между репликами, замену весов, возврат к прежним весам при ошибке и восстановление стандартных значений. Для проверки распознавания живой речи задайте вопрос через микрофон колонки.

## Установка весов

После загрузки ZIP выполните на ПК. Укажите адрес своей колонки и порт ADB. Скрипт скачивает оба файла с закреплённой ревизии модели и сверяет их размер и SHA-256.

```powershell
.\Get-Models.ps1
$stationSerial = Read-Host 'Адрес колонки и порт ADB'
adb connect $stationSerial
$pluginData = '/data/opt/jarvisd/plugins/tinyasr-classic/data'
adb -s $stationSerial shell mkdir -p $pluginData
adb -s $stationSerial push .\model-cache\en-ru-uk.tzf "$pluginData/en-ru-uk.tzf"
adb -s $stationSerial push .\model-cache\silero_vad.onnx "$pluginData/silero_vad.onnx"
```

Два файла занимают около 41 МБ. После копирования включите плагин в панели. Если он уже включён, откройте его карточку и нажмите **Проверить и применить веса**. Применение запускается, когда нет активной реплики.

Для совместимых альтернатив на том же языке укажите в карточке только имена файлов с расширениями `.tzf` и `.onnx`, без пути. Контрольную сумму файла можно получить через `Get-FileHash -Algorithm SHA256`. Сначала загрузите новые файлы под отдельными именами и сохраните предыдущие. TinyASR проверяет контрольные суммы перед заменой модели и при ошибке загрузки пытается восстановить прежние веса. Для исходных файлов используйте имена `en-ru-uk.tzf`, `silero_vad.onnx` и пустые поля SHA-256.
