# Сторонние компоненты

- **TinyASR** — движок `tinyasr` 0.1.0, исходная ревизия `39021c5372df3d311c9968583c60331e03ab097b`. В `vendor/tinyasr` сохранены исходники и лицензия GPL-3.0-or-later. Добавлен потоковый адаптер `src/online.rs` и его экспорт в `src/lib.rs`. В 0.5.0 адаптер может пропускать построение промежуточного текста. Публичные конструкторы по-прежнему включают его. Commit и состояние декодера сохраняются. В тестах TinyPar используется относительный путь к необязательному образцу. [Исходный проект TinyASR](https://github.com/dkaraush/tinyasr)
- **YaJarvis Plugin SDK** — MIT. Скрипт подготовки копирует текст лицензии вместе с закреплённой версией SDK. [Исходный проект YaJarvis](https://github.com/newfpv/YaJarvis)
- **Модель Telegram TinyASR en-ru-uk** — GPL-3.0 по карточке модели. Архив загружается отдельно, ревизия и контрольные суммы находятся в `model-manifest.json`. [Карточка модели](https://huggingface.co/TelegramMessenger/TinyASR)
- **Silero VAD** — MIT. Текст лицензии находится в `LICENSES/SILERO-LICENSE.txt`. [Исходный проект Silero VAD](https://github.com/snakers4/silero-vad)
- **Зависимости Rust** зафиксированы в `Cargo.lock`. Сведения о лицензиях и их тексты входят в исходные архивы соответствующих крейтов.

Тестовая фраза в `tests/fixtures` синтезирована Piper с моделью `ru_RU-denis-medium`. Движок синтеза и модель голоса в пакет не входят.
