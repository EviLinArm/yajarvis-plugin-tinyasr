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

Если Zig расположен вне `PATH`, передайте `-ZigDirectory` с путём к каталогу `zig.exe`. Сборка создаёт `dist/tinyasr-classic-arm64.zip` и проверяет, что в нём статический AArch64 ELF без пользовательских путей машины сборки. Для ARM64 включён полный LTO, чтобы декодирование в проверенном сценарии H2 укладывалось в лимит Streaming. В ZIP входят манифест и исполняемый файл. Веса скачиваются отдельно.

## Проверка на ПК

```powershell
.\Get-Models.ps1
cargo test --locked
cargo clippy --locked --all-targets
python tools/test-provider.py target/release/tinyasr-classic.exe model-cache
python tools/test-install-models.py
python tools/test-download.py target/release/tinyasr-classic.exe
```

Тест загрузки без аргументов проверяет ответы сетевого RPC и локальный SOCKS-сервер. Для проверки скачивания закреплённых файлов добавьте `--live --direct`: тест потребует доступ к Hugging Face и скачает веса несколько раз во временные каталоги ПК.

Для проверки совпадения слов, границ и Commit с выдачей промежуточного текста запустите тест с проверенными весами:

```powershell
$env:TINYASR_TEST_ASSETS = (Resolve-Path .\model-cache).Path
cargo test --locked --release commit_only_preserves_words_boundaries_and_positions -- --ignored
```

В `tests/fixtures/daylight-stars.wav` находится синтетическая русская фраза «Почему днём не видно звёзд?». Тесты вызывают тот же RPC, что и ядро. Для парных замеров на Windows используется `tools/compare-provider.py`. Передайте два исполняемых файла, каталог весов, корпус с `references.json` и путь для отчёта. В справке есть параметры темпа передачи PCM и ослабления WAV.

## Установка весов

Откройте PowerShell на ПК после установки пакета через панель. Скрипт использует станцию, уже видимую в `adb devices`. Если `adb.exe` не в PATH, укажите его через `-AdbPath`.

```powershell
.\Install-Models.ps1 -Serial 'АДРЕС_СТАНЦИИ:5555'
```

Установщик сначала проверяет локальные стандартные файлы и переиспользует их. При необходимости он скачивает закреплённые файлы на ПК, проверяет размер и SHA-256 до и после распаковки и передаёт пару в отдельный каталог версии внутри `/data/opt/jarvisd/plugins/tinyasr-classic/data`. Станция использует уже установленные веса и без доступа в интернет. Повторный запуск установщика сверяет установленную пару. Для локального источника передайте `-ModelPath` и `-VadPath`. Подходят исходные файлы и проверенные архивы GZIP.

Если выбран `-Storage temporary`, установщик проверяет, что `/tmp` размещён на tmpfs. Ему нужна память под оба файла и ещё 128 МиБ для системы и декодера. Если запаса нет, установка останавливается до копирования. После успешной установки выберите `temporary` в карточке. При удалении временных данных установку потребуется повторить.

Для ручной установки или возврата к 0.4.0 скачайте файлы через `Get-Models.ps1` и поместите их под именами `en-ru-uk.tzf` и `silero_vad.onnx` непосредственно в каталог `data`. Сначала сверьте существующие файлы и сохраните прежнюю пару. Для альтернативных весов укажите имя и SHA-256 в карточке TinyASR. После сохранения нажмите **Проверить и применить веса** в паузе между репликами.
