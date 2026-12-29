# Совместимость с YaJarvis

TinyASR Classic 0.6.0 поддерживает два транспорта. В режиме Auto плагин принимает потоковое предложение Streaming STT v1 с PCM 16 кГц. Штатный YaJarvis 0.11.8 передаёт готовый WAV. Принудительный WAV отклоняет предложение потока до первого кадра. Метод `stt.transcribe` доступен отдельно.

| Ядро | Минимум и транспорт |
| --- | --- |
| Официальное | [YaJarvis 0.11.8](https://github.com/newfpv/YaJarvis/releases/tag/v0.11.8), ARM64, WAV |
| С расширением Classic Streaming STT | [Ревизия 367dc41](https://github.com/EviLinArm/YaJarvis/tree/367dc41467cc3a6fb6d0d6ec65fd872eb99db0ac), Streaming PCM и WAV |

На стенде ARM64 проверили TinyASR 0.5.1 и 0.6.0 с двумя версиями YaJarvis. На штатной 0.11.8 прошли WAV Online и WAV Context. На сборке `0.11.8-pr384.6` из [PR №384](https://github.com/newfpv/YaJarvis/pull/384/commits/9ecc5282a0f35291af93324a4d01d127a603542d) прошли Streaming PCM и принудительный WAV. В каждом сценарии тестовая фраза дошла до локального обработчика. Проверили также сохранение настроек при обновлении и откат плагина.

Тесты 0.6.0 относятся к указанным сборкам. [Таблица проверок](V0.6.0.md). Плагин использует SDK `367dc41467cc3a6fb6d0d6ec65fd872eb99db0ac`. В манифесте указан `min_core: 0.11.8`.
