use base64::{Engine as _, engine::general_purpose::STANDARD};
use config::{Config, MODEL, Mode, Tuning, VAD_STEP_MS, WavDecoder, Weights, load_verified};
use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process, streaming_stt as stt};
use serde::de::DeserializeOwned;
use std::{
    io,
    path::PathBuf,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self as std_mpsc, SyncSender},
    },
    time::{Duration, Instant},
};
use tinyasr::{Event, Models, Online, Transcription, Word};
use tokio::sync::{Notify, mpsc, oneshot};

mod config;
mod download;
#[allow(dead_code)]
mod wav;

#[cfg(all(target_os = "linux", target_arch = "aarch64", target_env = "musl"))]
#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

const PCM_BLOCK: usize = 640;
const PCM_QUEUE: usize = 24;
const WAV_TIMEOUT: Duration = Duration::from_secs(40);

type TextResult = Result<String, String>;
type TextReply = oneshot::Sender<TextResult>;

enum Input {
    Pcm(Vec<i16>),
    End(TextReply),
}

enum Job {
    Stream(
        mpsc::Receiver<Input>,
        Arc<StreamProgress>,
        Tuning,
        &'static str,
    ),
    Wav(Value, TextReply, Arc<AtomicBool>, Tuning, &'static str),
    Reload(oneshot::Sender<Result<bool, String>>),
    SelfTest(oneshot::Sender<bool>),
}

#[derive(Default)]
struct StreamProgress {
    cancelled: AtomicBool,
    queued: AtomicUsize,
    peak: AtomicUsize,
}

impl StreamProgress {
    fn enqueue(&self, samples: usize) {
        let queued = self.queued.fetch_add(samples, Ordering::Relaxed) + samples;
        self.peak.fetch_max(queued, Ordering::Relaxed);
    }

    fn dequeue(&self, samples: usize) {
        self.queued.fetch_sub(samples, Ordering::Relaxed);
    }
}

struct Active {
    offer: stt::Open,
    received: u32,
    pending: Vec<i16>,
    send: Option<mpsc::Sender<Input>>,
    progress: Arc<StreamProgress>,
}

impl Drop for Active {
    fn drop(&mut self) {
        self.progress.cancelled.store(true, Ordering::Release);
    }
}

struct CancelWav(Arc<AtomicBool>);

impl Drop for CancelWav {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ModelState {
    #[default]
    Checking,
    Loading,
    Applying,
    Ready,
    Missing,
    Failed,
    Stopped,
}

impl ModelState {
    fn loading(self) -> bool {
        matches!(self, Self::Checking | Self::Loading | Self::Applying)
    }
}

#[derive(Default)]
struct State {
    active: Option<Active>,
    latest: u64,
    batch: bool,
    worker: Option<SyncSender<Job>>,
    config: Config,
    config_error: Option<String>,
    loaded_weights: Option<Weights>,
    weights_source: Option<&'static str>,
    languages: Vec<String>,
    load_error: Option<String>,
    model_state: ModelState,
    model_loaded: Arc<Notify>,
    last_request: Option<(&'static str, &'static str, Tuning)>,
    download_task: Option<tokio::task::AbortHandle>,
    download_route: Option<download::RouteKind>,
    download_message: Option<&'static str>,
}

impl State {
    fn ready_worker(&self) -> Result<&SyncSender<Job>, String> {
        if self.model_state.loading() {
            return Err("weights_loading".into());
        }
        self.worker
            .as_ref()
            .filter(|_| self.loaded_weights.is_some())
            .ok_or_else(|| self.load_error.clone().unwrap_or_else(|| "stopped".into()))
    }

    fn language(&self, profile: &str) -> Result<&'static str, String> {
        let language = self.config.tuning.language.resolve(profile)?;
        if !self.languages.iter().any(|code| code == language) {
            return Err("model_language_unavailable".into());
        }
        Ok(language)
    }
}

#[derive(Clone)]
struct DownloadContext {
    host: process::HostLink,
    dirs: [PathBuf; 2],
}

#[derive(Clone)]
struct Provider(Arc<Mutex<State>>, Option<DownloadContext>);

fn read<T: DeserializeOwned>(params: Value) -> Result<T, String> {
    serde_json::from_value(params).map_err(|_| "invalid_request".into())
}

fn check_model(model: &str) -> Result<(), String> {
    if model.is_empty() || model == MODEL {
        Ok(())
    } else {
        Err("unsupported_model".into())
    }
}

struct Loaded {
    models: Models,
    weights: Weights,
    paths: [PathBuf; 2],
    threads: usize,
}

impl Loaded {
    fn new(paths: [PathBuf; 2], weights: Weights) -> Result<Self, String> {
        Ok(Self {
            models: load_verified(paths.clone())?,
            weights,
            paths,
            threads: 1,
        })
    }

    fn set_threads(&mut self, threads: usize) {
        if self.threads != threads {
            self.models.set_threads(threads);
            self.threads = threads;
        }
    }
}

fn reload(
    loaded: &mut Option<Loaded>,
    dirs: &[PathBuf; 2],
    weights: Weights,
    verified: impl FnOnce(),
) -> Result<bool, String> {
    let paths = weights.verify(&dirs[0], &dirs[1])?;
    verified();
    if loaded
        .as_ref()
        .is_some_and(|loaded| loaded.weights == weights && loaded.paths == paths)
    {
        return Ok(false);
    }
    // Keep only one recognizer in memory on Lite 1, including during a rollback.
    let fallback = loaded
        .as_ref()
        .map(|current| {
            current
                .weights
                .verify(&dirs[0], &dirs[1])
                .map(|paths| (paths, current.weights.clone()))
                .map_err(|_| "previous_weights_unavailable")
        })
        .transpose()?;
    loaded.take();
    match Loaded::new(paths, weights) {
        Ok(next) => {
            *loaded = Some(next);
            Ok(true)
        }
        Err(error) => {
            if let Some((paths, old)) = fallback {
                let restored = Loaded::new(paths, old);
                *loaded =
                    Some(restored.map_err(|_| format!("{error}; previous_weights_unavailable"))?);
            }
            Err(error)
        }
    }
}

fn update_weights(
    shared: &Weak<Mutex<State>>,
    dirs: &[PathBuf; 2],
    loaded: &mut Option<Loaded>,
    initial: bool,
) -> Result<bool, String> {
    let begin = Instant::now();
    loop {
        let state = shared.upgrade().ok_or("stopped")?;
        let weights = {
            let mut state = state.lock().unwrap();
            if state.worker.is_none() {
                return Err("stopped".into());
            }
            state.model_state = ModelState::Checking;
            state.config.weights.clone()
        };
        let result = reload(loaded, dirs, weights.clone(), || {
            let mut state = state.lock().unwrap();
            if state.worker.is_some() {
                state.model_state = if initial {
                    ModelState::Loading
                } else {
                    ModelState::Applying
                };
            }
        });
        if initial && result.is_err() && loaded.is_none() && weights != Weights::default() {
            let _ = reload(loaded, dirs, Weights::default(), || {});
        }
        let mut state = state.lock().unwrap();
        if state.worker.is_none() {
            return Err("stopped".into());
        }
        if state.config.weights != weights {
            continue;
        }
        state.loaded_weights = loaded.as_ref().map(|model| model.weights.clone());
        state.weights_source = loaded
            .as_ref()
            .map(|model| model.weights.source(&model.paths[0]));
        state.languages = loaded
            .as_ref()
            .map(|model| {
                model
                    .models
                    .langs()
                    .into_iter()
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        state.load_error = result.as_ref().err().cloned();
        state.model_state = if loaded.is_some() {
            eprintln!(
                "{}",
                json!({"event":"stt_ready","model":MODEL,
                "threads":state.config.tuning.threads,"load_ms":begin.elapsed().as_millis()})
            );
            ModelState::Ready
        } else if state
            .load_error
            .as_ref()
            .is_some_and(|e| e.starts_with("missing_weights"))
        {
            ModelState::Missing
        } else {
            ModelState::Failed
        };
        if loaded.is_none() {
            let reason = state
                .load_error
                .as_deref()
                .and_then(|error| error.split([':', ';']).next())
                .unwrap_or("unknown");
            eprintln!("{}", json!({"event":"stt_unavailable","reason":reason}));
        }
        state.model_loaded.notify_waiters();
        return result;
    }
}

fn append_words(text: &mut String, words: Vec<Word>) -> Result<(), String> {
    for word in words {
        let space = !text.is_empty() && !word.join;
        if text.len() + word.text.len() + usize::from(space) > stt::MAX_TEXT_BYTES {
            return Err("transcript_limit".into());
        }
        if space {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
    Ok(())
}

struct Decode<'m> {
    online: Online<'m>,
    text: String,
    time: Duration,
    samples: usize,
    tuning: Tuning,
}

impl<'m> Decode<'m> {
    fn new(models: &'m Models, tuning: Tuning, language: &str) -> Result<Self, String> {
        let mut online = Online::with_pause(models, language, tuning.pause_ms / VAD_STEP_MS)?;
        online.set_emit_partial(false);
        Ok(Self {
            online,
            text: String::new(),
            time: Duration::ZERO,
            samples: 0,
            tuning,
        })
    }

    fn append(&mut self, events: Vec<Event>) -> Result<(), String> {
        for event in events {
            if let Event::Commit(words) = event {
                append_words(&mut self.text, words)?;
            }
        }
        Ok(())
    }

    fn push(&mut self, pcm: &[i16], gain: f32) -> Result<(), String> {
        let start = Instant::now();
        convert_pcm(pcm, gain, |floats| {
            let events = self.online.push(floats);
            self.append(events)
        })?;
        self.samples += pcm.len();
        self.time += start.elapsed();
        Ok(())
    }

    fn finish(mut self, mode: &str) -> TextResult {
        let start = Instant::now();
        let events = self.online.finish();
        self.append(events)?;
        self.time += start.elapsed();
        decode_log(mode, self.samples, self.time, self.tuning);
        Ok(self.text)
    }
}

fn convert_pcm(
    pcm: &[i16],
    gain: f32,
    mut push: impl FnMut(&[f32]) -> Result<(), String>,
) -> Result<(), String> {
    let mut floats = [0.0; PCM_BLOCK];
    let scale = gain / 32768.0;
    for block in pcm.chunks(floats.len()) {
        for (dst, &sample) in floats.iter_mut().zip(block) {
            *dst = f32::from(sample) * scale;
        }
        push(&floats[..block.len()])?;
    }
    Ok(())
}

fn decode_log(mode: &str, samples: usize, elapsed: Duration, tuning: Tuning) {
    eprintln!(
        "{}",
        json!({"event":"stt_done","mode":mode,"samples":samples,
        "decode_us":elapsed.as_micros(),"threads":tuning.threads,"vad_pause_ms":tuning.pause_ms})
    );
}

fn stream_job(
    models: &Models,
    mut input: mpsc::Receiver<Input>,
    progress: &StreamProgress,
    tuning: Tuning,
    language: &str,
) {
    let Ok(mut decoder) = Decode::new(models, tuning, language) else {
        return;
    };
    let mut failure = None;
    while let Some(message) = input.blocking_recv() {
        if progress.cancelled.load(Ordering::Acquire) {
            return;
        }
        match message {
            Input::Pcm(pcm) => {
                progress.dequeue(pcm.len());
                if failure.is_none() {
                    failure = decoder.push(&pcm, 1.0).err();
                }
            }
            Input::End(reply) => {
                let result = failure.map_or_else(|| decoder.finish("stream"), Err);
                if !progress.cancelled.load(Ordering::Acquire) {
                    let _ = reply.send(result);
                }
                return;
            }
        }
    }
}

fn batch_job(
    models: &Models,
    request: &Value,
    tuning: Tuning,
    language: &str,
    cancelled: &AtomicBool,
) -> TextResult {
    if cancelled.load(Ordering::Acquire) {
        return Err("cancelled".into());
    }
    if request["format"] != "wav" || request["rate"] != stt::RATE {
        return Err("expected_16khz_wav".into());
    }
    let max_bytes = stt::MAX_SAMPLES as usize * 2 + 4096;
    let payload = request["audio_b64"]
        .as_str()
        .filter(|s| s.len() <= max_bytes.div_ceil(3) * 4)
        .ok_or("missing_or_oversized_audio")?;
    let bytes = STANDARD.decode(payload).map_err(|_| "invalid_base64")?;
    if bytes.len() > max_bytes {
        return Err("wav_limit".into());
    }
    let pcm = wav::pcm_bytes(&bytes)?;
    let samples = pcm.len() / 2;
    if samples > stt::MAX_SAMPLES as usize {
        return Err("wav_limit".into());
    }
    let check = || -> Result<(), String> {
        if cancelled.load(Ordering::Acquire) {
            Err("cancelled".into())
        } else {
            Ok(())
        }
    };
    check()?;
    match tuning.wav_decoder {
        WavDecoder::Online => {
            // At the next tested level, boosting Online produced more substitutions.
            let gain = wav::quiet_gain(pcm, 128);
            let mut decoder = Decode::new(models, tuning, language)?;
            let mut block = [0i16; PCM_BLOCK];
            for bytes in pcm.chunks(PCM_BLOCK * 2) {
                check()?;
                for (sample, source) in block.iter_mut().zip(wav::samples(bytes)) {
                    *sample = source;
                }
                decoder.push(&block[..bytes.len() / 2], gain)?;
            }
            check()?;
            decoder.finish("wav_online")
        }
        WavDecoder::Context => {
            let gain = wav::quiet_gain(pcm, 512);
            let start = Instant::now();
            let mut decoder = Transcription::new(models, language, tuning.beam)?;
            let mut text = String::new();
            let mut consume = |decoder: &mut Transcription<'_>| -> Result<(), String> {
                loop {
                    check()?;
                    let Some(piece) = decoder.next() else {
                        return Ok(());
                    };
                    append_words(&mut text, piece)?;
                }
            };
            let mut floats = [0.0; PCM_BLOCK];
            let scale = gain / 32768.0;
            for chunk in pcm.chunks(wav::RATE * 2) {
                for bytes in chunk.chunks(PCM_BLOCK * 2) {
                    for (sample, source) in floats.iter_mut().zip(wav::samples(bytes)) {
                        *sample = f32::from(source) * scale;
                    }
                    decoder.push(&floats[..bytes.len() / 2]);
                }
                consume(&mut decoder)?;
            }
            decoder.finish();
            consume(&mut decoder)?;
            decode_log("wav_context", samples, start.elapsed(), tuning);
            Ok(text)
        }
    }
}

impl Provider {
    fn start(
        dirs: [PathBuf; 2],
        settings: &Map<String, Value>,
        before_load: impl FnOnce() + Send + 'static,
    ) -> Self {
        let (config, config_error) = match Config::read(settings) {
            Ok(config) => (config, None),
            Err(error) => (Config::default(), Some(error)),
        };
        let (worker, work) = std_mpsc::sync_channel(1);
        let state = Arc::new(Mutex::new(State {
            config,
            config_error,
            worker: Some(worker),
            ..State::default()
        }));
        let shared = Arc::downgrade(&state);
        let started = std::thread::Builder::new()
            .name("tinyasr-decode".into())
            .spawn(move || {
                let mut loaded = None;
                before_load();
                let _ = update_weights(&shared, &dirs, &mut loaded, true);
                while let Ok(job) = work.recv() {
                    match job {
                        Job::Stream(input, progress, tuning, language) => {
                            if let Some(loaded) = loaded.as_mut() {
                                loaded.set_threads(tuning.threads);
                                stream_job(&loaded.models, input, &progress, tuning, language);
                            }
                        }
                        Job::Wav(params, reply, cancelled, tuning, language) => {
                            let text = loaded
                                .as_mut()
                                .ok_or_else(|| "weights_not_loaded".into())
                                .and_then(|loaded| {
                                    loaded.set_threads(tuning.threads);
                                    batch_job(&loaded.models, &params, tuning, language, &cancelled)
                                });
                            if let Some(state) = shared.upgrade() {
                                state.lock().unwrap().batch = false;
                            }
                            let _ = reply.send(text);
                        }
                        Job::Reload(reply) => {
                            let _ = reply.send(update_weights(&shared, &dirs, &mut loaded, false));
                        }
                        Job::SelfTest(reply) => {
                            let result = loaded.as_ref().is_some_and(|loaded| {
                                let tuning = Tuning::default();
                                Decode::new(&loaded.models, tuning, "ru")
                                    .and_then(|mut decoder| {
                                        decoder.push(&[0; PCM_BLOCK], 1.0)?;
                                        decoder.finish("self_test")
                                    })
                                    .is_ok_and(|text| text.is_empty())
                            });
                            if let Some(state) = shared.upgrade() {
                                state.lock().unwrap().batch = false;
                            }
                            let _ = reply.send(result);
                        }
                    }
                }
            });
        if started.is_err() {
            let mut state = state.lock().unwrap();
            state.worker = None;
            state.model_state = ModelState::Failed;
            state.load_error = Some("worker_start_failed".into());
        }
        Self(state, None)
    }

    fn weights_status(&self) -> Value {
        let state = self.0.lock().unwrap();
        let mut message = match &state.loaded_weights {
            Some(weights) => {
                let (asr, vad) = weights.names();
                let source = state.weights_source.unwrap_or("каталог плагина");
                format!("Активные веса — {asr} и {vad}. Источник — {source}.")
            }
            None => "Веса не загружены.".into(),
        };
        let tuning = state.config.tuning;
        message.push_str(&format!(
            " Потоки для следующей реплики — {}. Пауза TinyASR — {} мс.",
            tuning.threads, tuning.pause_ms
        ));
        message.push_str(match state.model_state {
            ModelState::Checking => " Проверяю контрольные суммы.",
            ModelState::Loading => " Загружаю модель.",
            ModelState::Applying => " Применяю веса.",
            ModelState::Ready => " Модель готова.",
            ModelState::Missing => " Установите стандартные веса в этой карточке или с ПК.",
            ModelState::Failed => " Проверьте файлы и повторите применение.",
            ModelState::Stopped => " Декодер остановлен.",
        });
        message.push_str(&format!(
            " TinyASR {}. Настройки следующей реплики: {:?}, {:?}, WAV {:?}.",
            env!("CARGO_PKG_VERSION"),
            tuning.mode,
            tuning.language,
            tuning.wav_decoder
        ));
        if tuning.wav_decoder == WavDecoder::Context {
            message.push_str(&format!(" Beam {} для WAV Context.", tuning.beam));
        }
        if let Some((mode, language, previous)) = state.last_request {
            message.push_str(&format!(
                " Последний запрос: {mode}, язык {language}, потоки {}.",
                previous.threads
            ));
        }
        if !state.model_state.loading()
            && state.loaded_weights.as_ref() != Some(&state.config.weights)
        {
            message.push_str(" Сохранённые файлы ждут применения.");
        }

        if let Some(error) = state.config_error.as_ref().or(state.load_error.as_ref()) {
            message.push_str(&format!(" Ошибка — {error}."));
        }
        let route = state
            .download_route
            .map_or("Маршрут недоступен", download::RouteKind::label);
        message.push_str(&format!(
            " Маршрут загрузки (последняя проверка) — {route}."
        ));
        if let Some(status) = state.download_message {
            message.push(' ');
            message.push_str(status);
        }
        json!({ "message": message, "ready": state.model_state == ModelState::Ready })
    }

    async fn check_download_route(&self) -> Value {
        let Some(context) = &self.1 else {
            return json!({"message": "Маршрут недоступен."});
        };
        let vpn_only = {
            let state = self.0.lock().unwrap();
            if let Some(error) = &state.config_error {
                return json!({"message": error});
            }
            state.config.vpn_only
        };
        let route = download::Route::query(&context.host, vpn_only).await;
        let (kind, message) = match route {
            Ok(route) => {
                let kind = route.kind();
                (
                    Some(kind),
                    format!(
                        "Маршрут загрузки — {}. Правило TinyASR Classic находится в разделе Сеть → VPN.",
                        kind.label()
                    ),
                )
            }
            Err(error) => (None, error.message().into()),
        };
        let mut state = self.0.lock().unwrap();
        if state.config.vpn_only != vpn_only || state.config_error.is_some() {
            return json!({"message": "Настройки изменились. Проверьте маршрут снова."});
        }
        if state.download_task.is_none() {
            state.download_route = kind;
        }
        json!({"message": message})
    }

    fn install_weights(&self) -> Value {
        let Some(context) = self.1.clone() else {
            return json!({"message": "Маршрут недоступен. Используйте Install-Models.ps1 на ПК."});
        };
        let mut state = self.0.lock().unwrap();
        if let Some(error) = &state.config_error {
            return json!({"message": error});
        }
        if state.worker.is_none() {
            return json!({"message": "Декодер остановлен."});
        }
        if state.download_task.is_some() {
            return json!({"message": "Установка уже идёт. Откройте «Состояние TinyASR»."});
        }
        let config = state.config.clone();
        if let Err(error) = config.weights.download_root(&context.dirs[0]) {
            return json!({"message": error});
        }
        state.download_route = None;
        state.download_message = Some("Проверяю локальные веса.");
        let provider = self.clone();
        let task = tokio::spawn(async move {
            let result = tokio::time::timeout(
                Duration::from_secs(260),
                provider.download_weights(&context, &config),
            )
            .await;
            let message = match result {
                Ok(Ok(message)) | Ok(Err(message)) => message,
                Err(_) => "Установка превысила лимит времени. Проверьте маршрут и повторите.",
            };
            let mut state = provider.0.lock().unwrap();
            state.download_task.take();
            state.download_message = Some(message);
        });
        state.download_task = Some(task.abort_handle());
        json!({"message": "Установка началась. Маршрут и результат появятся в «Состояние TinyASR»."})
    }

    async fn download_weights(
        &self,
        context: &DownloadContext,
        config: &Config,
    ) -> Result<&'static str, &'static str> {
        let weights = config.weights.clone();
        let [data, vad] = context.dirs.clone();
        let cached = tokio::task::spawn_blocking(move || weights.verify(&data, &vad).is_ok())
            .await
            .map_err(|_| "Не удалось проверить локальные веса.")?;
        if !cached {
            let (root, temporary) = config
                .weights
                .download_root(&context.dirs[0])
                .map_err(|_| "Не удалось открыть каталог для загрузки.")?;
            let route = download::Route::query(&context.host, config.vpn_only)
                .await
                .map_err(download::DownloadError::message)?
                .kind();
            {
                let mut state = self.0.lock().unwrap();
                state.download_route = Some(route);
                state.download_message = Some("Скачиваю модель и VAD.");
            }
            download::install(
                &context.host,
                config.vpn_only,
                route,
                root,
                temporary,
                &context.dirs[0],
            )
            .await
            .map_err(download::DownloadError::message)?;
        }
        self.0.lock().unwrap().download_message =
            Some("Веса проверены. Ожидаю паузу между репликами.");
        for _ in 0..200 {
            let reload = {
                let mut state = self.0.lock().unwrap();
                if state.config.weights != config.weights || state.config_error.is_some() {
                    return Ok(
                        "Веса сохранены. Настройки изменились. При необходимости нажмите «Проверить и применить веса».",
                    );
                }
                if state.model_state == ModelState::Ready
                    && state.loaded_weights.as_ref() == Some(&config.weights)
                {
                    return Ok("Проверенные стандартные веса уже активны.");
                }
                if state.worker.is_none() {
                    return Err("Декодер остановлен. Проверенные файлы сохранены.");
                }
                Self::queue_reload(&mut state).ok()
            };
            if let Some(result) = reload {
                return match result.await {
                    Ok(Ok(_)) => Ok("Стандартные веса применены. Распознавание готово."),
                    _ => Err(
                        "Файлы сохранены, но модель не загрузилась. Проверьте состояние и повторите применение.",
                    ),
                };
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok("Веса сохранены. В паузе между репликами нажмите «Проверить и применить веса».")
    }

    fn queue_reload(
        state: &mut State,
    ) -> Result<oneshot::Receiver<Result<bool, String>>, &'static str> {
        if state.active.is_some() || state.batch || state.model_state.loading() {
            return Err("Дождитесь окончания распознавания или загрузки и повторите.");
        }
        let (reply, result) = oneshot::channel();
        if !state
            .worker
            .as_ref()
            .is_some_and(|worker| worker.try_send(Job::Reload(reply)).is_ok())
        {
            return Err("Декодер занят или остановлен. Повторите позже.");
        }
        state.model_state = ModelState::Checking;
        Ok(result)
    }

    async fn apply_weights(&self) -> Value {
        let result = {
            let mut state = self.0.lock().unwrap();
            if let Some(error) = &state.config_error {
                return json!({ "message": error });
            }
            match Self::queue_reload(&mut state) {
                Ok(result) => result,
                Err(message) => return json!({ "message": message }),
            }
        };
        let message = match result.await {
            Ok(Ok(true)) => "Веса применены. Можно продолжать распознавание.".into(),
            Ok(Ok(false)) => "Контрольные суммы совпали. Эти веса уже активны.".into(),
            Ok(Err(error)) => {
                format!("Не удалось применить веса. {error}. См. «Состояние TinyASR».")
            }
            Err(_) => "Декодер остановился во время загрузки.".into(),
        };
        json!({ "message": message })
    }

    async fn wait_for_model(&self, stream: bool) -> Result<(), String> {
        let loaded = {
            let state = self.0.lock().unwrap();
            if !state.model_state.loading() || (stream && state.config.tuning.mode == Mode::Wav) {
                return Ok(());
            }
            state.model_loaded.clone()
        };
        let notified = loaded.notified();
        if self.0.lock().unwrap().model_state.loading() {
            // H1 allows two seconds for stream.open. Reserve time for the reply.
            tokio::time::timeout(Duration::from_millis(1400), notified)
                .await
                .map_err(|_| "weights_loading")?;
        }
        Ok(())
    }

    fn open(&self, offer: stt::Open) -> Result<Value, String> {
        if !offer.supported() {
            return Ok(json!(stt::OpenReply::Unsupported));
        }
        let mut state = self.0.lock().unwrap();
        if state.config.tuning.mode == Mode::Wav {
            return Ok(json!(stt::OpenReply::Unsupported));
        }
        check_model(&offer.model)?;
        if state.batch || offer.session <= state.latest {
            return Err("busy_or_stale_session".into());
        }
        state.ready_worker()?;
        let language = state.language(&offer.language)?;
        state.active.take();
        let (send, input) = mpsc::channel(PCM_QUEUE);
        let progress = Arc::new(StreamProgress::default());
        state
            .ready_worker()?
            .try_send(Job::Stream(
                input,
                progress.clone(),
                state.config.tuning,
                language,
            ))
            .map_err(|_| "decoder_busy")?;
        let session = offer.session;
        state.latest = session;
        state.last_request = Some(("Streaming", language, state.config.tuning));
        state.active = Some(Active {
            offer,
            received: 0,
            pending: Vec::with_capacity(PCM_BLOCK),
            send: Some(send),
            progress,
        });
        Ok(json!(stt::OpenReply::Ready {
            session,
            version: stt::VERSION
        }))
    }

    fn feed(&self, params: Value) -> Result<Value, String> {
        let frame: stt::Audio = read(params)?;
        let mut state = self.0.lock().unwrap();
        let active = state.active.as_mut().ok_or("unknown_session")?;
        let pcm = frame.decode(&active.offer, active.received)?;
        let send = active.send.as_ref().ok_or("already_finalizing")?;
        // Bound queued audio in samples. Short RPC frames must not exhaust the
        // queue before the decoder has had enough samples for one step.
        let mut rest = pcm.as_slice();
        while !rest.is_empty() {
            let (head, tail) = rest.split_at(rest.len().min(PCM_BLOCK - active.pending.len()));
            active.pending.extend_from_slice(head);
            rest = tail;
            if active.pending.len() == PCM_BLOCK {
                let block = std::mem::replace(&mut active.pending, Vec::with_capacity(PCM_BLOCK));
                active.progress.enqueue(PCM_BLOCK);
                if send.try_send(Input::Pcm(block)).is_err() {
                    active.progress.dequeue(PCM_BLOCK);
                    state.active.take();
                    return Err("pcm_queue_overflow".into());
                }
            }
        }
        active.received += frame.samples;
        Ok(json!(stt::Ack {
            session: frame.session,
            received: active.received
        }))
    }

    async fn end(&self, params: Value) -> Result<Value, String> {
        let end: stt::End = read(params)?;
        let begin = Instant::now();
        let (send, progress, tail) = {
            let mut state = self.0.lock().unwrap();
            let active = state.active.as_mut().ok_or("unknown_session")?;
            if active.offer.session != end.session || active.received != end.samples {
                return Err("invalid_end".into());
            }
            (
                active.send.take().ok_or("already_finalizing")?,
                active.progress.clone(),
                std::mem::take(&mut active.pending),
            )
        };
        let (reply, result) = oneshot::channel();
        let finished = tokio::time::timeout(std::time::Duration::from_millis(3800), async {
            if !tail.is_empty() {
                progress.enqueue(tail.len());
                send.send(Input::Pcm(tail)).await.map_err(|_| "cancelled")?;
            }
            send.send(Input::End(reply))
                .await
                .map_err(|_| "cancelled")?;
            result
                .await
                .map_err(|_| "cancelled")?
                .map_err(|_| "decode_failed")
        })
        .await;
        {
            let mut state = self.0.lock().unwrap();
            if progress.cancelled.load(Ordering::Acquire)
                || !state
                    .active
                    .as_ref()
                    .is_some_and(|a| a.offer.session == end.session)
            {
                return Err("cancelled".into());
            }
            state.active.take();
        }
        let text = finished.map_err(|_| "final_timeout")??;
        eprintln!(
            "{}",
            json!({"event":"stt_final","mode":"stream","samples":end.samples,
            "queued_peak_ms":progress.peak.load(Ordering::Relaxed) / 16,
            "end_us":begin.elapsed().as_micros()})
        );
        Ok(json!(stt::Final {
            session: end.session,
            samples: end.samples,
            text
        }))
    }

    async fn batch(&self, params: Value) -> Result<Value, String> {
        check_model(params["model"].as_str().unwrap_or(""))?;
        self.wait_for_model(false).await?;
        let (reply, result) = oneshot::channel();
        let cancelled = CancelWav(Arc::new(AtomicBool::new(false)));
        {
            let mut state = self.0.lock().unwrap();
            if state.active.is_some() || state.batch {
                return Err("decoder_busy".into());
            }
            state.ready_worker()?;
            let language = state.language(params["language"].as_str().unwrap_or(""))?;
            let tuning = state.config.tuning;
            state
                .ready_worker()?
                .try_send(Job::Wav(
                    params,
                    reply,
                    cancelled.0.clone(),
                    tuning,
                    language,
                ))
                .map_err(|_| "decoder_busy")?;
            state.batch = true;
            let label = match tuning.wav_decoder {
                WavDecoder::Online => "WAV Online",
                WavDecoder::Context => "WAV Context",
            };
            state.last_request = Some((label, language, tuning));
        }
        let result = tokio::time::timeout(WAV_TIMEOUT, result)
            .await
            .map_err(|_| "wav_timeout")?
            .map_err(|_| "worker_stopped")??;
        Ok(json!({"text":result}))
    }

    async fn self_test(&self) -> Result<Value, String> {
        let (reply, result) = oneshot::channel();
        {
            let mut state = self.0.lock().unwrap();
            if state.active.is_some() || state.batch {
                return Err("decoder_busy".into());
            }
            state
                .ready_worker()?
                .try_send(Job::SelfTest(reply))
                .map_err(|_| "decoder_busy")?;
            state.batch = true;
        }
        let ready = result.await.map_err(|_| "worker_stopped")?;
        Ok(json!({"message":if ready {
            "Модель готова. Проверка тишиной прошла."
        } else {
            "Проверка тишиной не прошла. Откройте «Состояние TinyASR»."
        }}))
    }
}

impl Plugin for Provider {
    fn request(&self, method: &str, params: Value) -> Response<'_> {
        let method = method.to_owned();
        Box::pin(async move {
            match method.as_str() {
                stt::OPEN => {
                    let offer: stt::Open = read(params)?;
                    if offer.supported() {
                        self.wait_for_model(true).await?;
                    }
                    self.open(offer)
                }
                stt::FEED => self.feed(params),
                stt::END => self.end(params).await,
                stt::CANCEL => {
                    let req: stt::Cancel = read(params)?;
                    let mut state = self.0.lock().unwrap();
                    if state
                        .active
                        .as_ref()
                        .is_some_and(|a| a.offer.session == req.session)
                    {
                        state.active.take();
                    }
                    Ok(Value::Null)
                }
                "stt.transcribe" => self.batch(params).await,
                "panel.action" => match params["action"].as_str() {
                    Some("weights-status") => Ok(self.weights_status()),
                    Some("apply-weights") => Ok(self.apply_weights().await),
                    Some("install-weights") => Ok(self.install_weights()),
                    Some("check-download-route") => Ok(self.check_download_route().await),
                    Some("self-test") => self.self_test().await,
                    _ => Err("unsupported_panel_action".into()),
                },
                "uninstall" => Ok(Value::Null),
                _ => Err("unsupported_method".into()),
            }
        })
    }

    fn configure(&self, settings: Map<String, Value>) {
        let config = Config::read(&settings);
        let mut state = self.0.lock().unwrap();
        if config.as_ref().map(|next| next.vpn_only) != Ok(state.config.vpn_only) {
            if let Some(task) = state.download_task.take() {
                task.abort();
                state.download_message =
                    Some("Установка прервана после изменения настроек VPN. Запустите её снова.");
            }
            state.download_route = None;
        }
        match config {
            Ok(config) => {
                state.config = config;
                state.config_error = None;
            }
            Err(error) => state.config_error = Some(error),
        }
    }

    fn stop(&self) {
        let mut state = self.0.lock().unwrap();
        if let Some(task) = state.download_task.take() {
            task.abort();
        }
        state.active.take();
        state.worker.take();
        state.model_state = ModelState::Stopped;
        state.model_loaded.notify_waiters();
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let dir = args
        .next()
        .map_or_else(|| PathBuf::from("."), PathBuf::from);
    let vad = args.next().map_or_else(|| dir.clone(), PathBuf::from);
    if args.next().is_some() {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    process::serve_rpc(move |init, host| {
        let dirs = [dir, vad];
        let mut provider = Provider::start(dirs.clone(), &init.settings, || {});
        provider.1 = Some(DownloadContext { host, dirs });
        Ok(Box::new(provider))
    })
    .await
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn init_returns_while_the_loader_is_delayed() {
        let (release, hold) = std_mpsc::channel::<()>();
        let started = Instant::now();
        let provider = Provider::start([PathBuf::new(), PathBuf::new()], &Map::new(), move || {
            let _ = hold.recv_timeout(Duration::from_secs(8));
        });
        assert!(started.elapsed() < Duration::from_secs(1));
        let state = provider.0.lock().unwrap();
        assert_eq!(state.ready_worker().unwrap_err(), "weights_loading");
        drop(state);
        provider.stop();
        release.send(()).unwrap();
    }

    fn open(session: u64) -> stt::Open {
        read(
            json!({"session":session,"version":1,"format":"pcm_s16le","rate":16000,"channels":1,
                    "max_frame_samples":1600,"max_samples":736000,"model":"","language":"ru"}),
        )
        .unwrap()
    }

    #[test]
    #[ignore = "requires the verified TinyASR model files"]
    fn commit_only_preserves_words_boundaries_and_positions() {
        let dir = PathBuf::from(std::env::var_os("TINYASR_TEST_ASSETS").expect("model directory"));
        let models = load_verified(Weights::default().verify(&dir, &dir).unwrap()).unwrap();
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/daylight-stars.wav");
        let pcm = wav::read(&fixture).unwrap();
        type WordTiming = (String, u32, u32, bool);
        let read = |partial, layout: &[usize]| {
            let mut online = Online::new(&models, "ru").unwrap();
            online.set_emit_partial(partial);
            let mut transcript: Vec<WordTiming> = Vec::new();
            let mut partials = 0;
            let mut append = |events: Vec<Event>| {
                for event in events {
                    match event {
                        Event::Commit(words) => transcript.extend(words.into_iter().map(|word| {
                            (
                                word.text,
                                word.start.to_bits(),
                                word.end.to_bits(),
                                word.join,
                            )
                        })),
                        Event::Partial { .. } => partials += 1,
                        _ => panic!("unexpected online event"),
                    }
                }
            };
            let mut offset = 0;
            for n in layout.iter().cycle() {
                if offset == pcm.len() {
                    break;
                }
                let end = (offset + n).min(pcm.len());
                let floats: Vec<_> = pcm[offset..end]
                    .iter()
                    .map(|sample| f32::from(*sample) / 32768.0)
                    .collect();
                append(online.push(&floats));
                offset = end;
            }
            append(online.finish());
            (transcript, online.endpoints().to_vec(), partials)
        };
        let (words, endpoints, partials) = read(true, &[640]);
        assert!(!words.is_empty() && partials > 0);
        for layout in [
            &[1][..],
            &[319],
            &[320],
            &[512],
            &[640],
            &[1600],
            &[1, 319, 320, 512, 640, 1600],
        ] {
            assert_eq!(read(false, layout), (words.clone(), endpoints.clone(), 0));
        }
    }

    #[test]
    fn full_queue_invalidates_only_the_old_session() {
        let (sender, jobs) = std_mpsc::sync_channel(1);
        let provider = Provider(
            Arc::new(Mutex::new(State {
                worker: Some(sender),
                model_state: ModelState::Ready,
                loaded_weights: Some(Weights::default()),
                languages: vec!["ru".into()],
                ..State::default()
            })),
            None,
        );
        provider.open(open(1)).unwrap();
        let Job::Stream(_paused, old, _, _) = jobs.recv().unwrap() else {
            panic!("expected stream")
        };
        let frame = STANDARD.encode([0; PCM_BLOCK * 2]);
        for i in 0..PCM_QUEUE {
            provider
                .feed(json!({"session":1,"offset":i*PCM_BLOCK,"samples":PCM_BLOCK,"pcm":frame}))
                .unwrap();
        }
        let failed = provider.feed(json!({"session":1,"offset":PCM_QUEUE*PCM_BLOCK,
                                         "samples":PCM_BLOCK,"pcm":frame}));
        assert_eq!(failed.unwrap_err(), "pcm_queue_overflow");
        assert!(old.cancelled.load(Ordering::Acquire));
        assert_eq!(old.queued.load(Ordering::Relaxed), PCM_QUEUE * PCM_BLOCK);
        assert!(provider.open(open(1)).is_err());
        provider.open(open(2)).unwrap();
        assert_eq!(
            provider
                .feed(json!({"session":1,"offset":0,"samples":PCM_BLOCK,"pcm":frame}))
                .unwrap_err(),
            "unexpected_offset_or_session"
        );
        assert_eq!(
            provider
                .feed(json!({"session":2,"offset":0,"samples":PCM_BLOCK,"pcm":frame}))
                .unwrap()["received"],
            PCM_BLOCK
        );
    }
}
