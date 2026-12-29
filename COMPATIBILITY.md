# Совместимость с YaJarvis

TinyASR Classic 0.5.0-v2 поддерживает два транспорта. В режиме Auto плагин принимает потоковое предложение Streaming STT v1 с PCM 16 кГц. Штатный YaJarvis 0.11.8 передаёт готовый WAV. Принудительный WAV отклоняет предложение потока до первого кадра. Метод `stt.transcribe` доступен отдельно.

| Ядро | Минимум и транспорт |
| --- | --- |
| Официальное | [YaJarvis 0.11.8](https://github.com/newfpv/YaJarvis/releases/tag/v0.11.8), ARM64, WAV |
| С расширением Classic Streaming STT | [Ревизия 367dc41](https://github.com/EviLinArm/YaJarvis/tree/367dc41467cc3a6fb6d0d6ec65fd872eb99db0ac), Streaming PCM и WAV |

На 29 декабря 2026 года [PR №384](https://github.com/newfpv/YaJarvis/pull/384) открыт. Проверенная голова — `644ea0cb3241661f0bad8002947fc7aa8a5be6e9`. Результат слияния и официальный стабильный выпуск с этим расширением отсутствуют. Плагин собран с закреплённым SDK `367dc41467cc3a6fb6d0d6ec65fd872eb99db0ac`. В манифесте указан `min_core: 0.11.8`.
