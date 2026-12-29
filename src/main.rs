use config::{Config, MODEL, Mode, Tuning, WavDecoder, Weights};
use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process, streaming_stt as stt};
use serde::de::DeserializeOwned;
use std::{
    io,
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc::{self as std_mpsc, SyncSender},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Notify, mpsc, oneshot};

mod config;
mod decode;
mod download;
mod speech;
mod storage;
mod wav;
mod worker;
use worker::LoadError;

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
    Reload(u64, oneshot::Sender<Result<bool, LoadError>>),
    SelfTest(oneshot::Sender<bool>),
}

#[derive(Default)]
struct StreamProgress {
    session: u64,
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
    last_stream: Option<Value>,
    batch: Option<Arc<AtomicBool>>,
    worker: Option<SyncSender<Job>>,
    config: Config,
    config_error: Option<String>,
    weights_revision: u64,
    loaded_weights: Option<Weights>,
    weights_source: Option<&'static str>,
    languages: Vec<String>,
    load_error: Option<String>,
    model_state: ModelState,
    model_loaded: Arc<Notify>,
    last_request: Option<(&'static str, &'static str, Tuning)>,
    download_task: Option<tokio::task::AbortHandle>,
    download_route: Option<download::RouteKind>,
    download_message: Option<String>,
    storage_warning: bool,
}

// A panic may leave a partially updated session. Discard it and fail closed
// instead of reusing that state or panicking on every subsequent RPC.
fn lock_state(shared: &Mutex<State>) -> MutexGuard<'_, State> {
    shared.lock().unwrap_or_else(|poisoned| {
        let mut state = poisoned.into_inner();
        state.shutdown(Some("worker_stopped"));
        shared.clear_poison();
        state
    })
}

impl State {
    fn discard(&mut self, reason: &'static str) {
        if let Some(active) = self.active.take() {
            let stats = json!({"event":"stt_discard","session":active.offer.session,
                "samples":active.received, "reason":reason,
                "stage":if active.send.is_some() {"feed"}else{"end"},
                "queued_peak_ms":active.progress.peak.load(Ordering::Relaxed)/16});
            drop(active);
            eprintln!("{stats}");
            self.last_stream = Some(stats);
        }
    }

    fn shutdown(&mut self, error: Option<&str>) {
        if let Some(task) = self.download_task.take() {
            task.abort();
        }
        if let Some(cancelled) = self.batch.take() {
            cancelled.store(true, Ordering::Release);
        }
        self.worker.take();
        self.discard("shutdown");
        self.loaded_weights = None;
        self.weights_source = None;
        self.languages.clear();
        self.load_error = error.map(str::to_owned);
        self.model_state = if error.is_some() {
            ModelState::Failed
        } else {
            ModelState::Stopped
        };
        self.model_loaded.notify_waiters();
    }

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
        let started = worker::spawn(&state, dirs, work, before_load);
        if started.is_err() {
            let mut state = lock_state(&state);
            state.worker = None;
            state.model_state = ModelState::Failed;
            state.load_error = Some("worker_start_failed".into());
        }
        Self(state, None)
    }

    fn weights_status(&self) -> Value {
        let state = lock_state(&self.0);
        let mut message = match &state.loaded_weights {
            Some(weights) => {
                let (asr, vad) = weights.names();
                let source = state.weights_source.unwrap_or("каталог плагина");
                format!("Активные веса — {asr} и {vad}. Источник — {source}.")
            }
            None => "Веса не загружены.".into(),
        };
        let tuning = state.config.tuning.clone();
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
            ModelState::Failed if state.worker.is_none() => {
                " Декодер остановлен. Выключите и снова включите плагин."
            }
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
        if let Some((mode, language, previous)) = &state.last_request {
            message.push_str(&format!(
                " Последний запрос: {mode}, язык {language}, потоки {}.",
                previous.threads
            ));
        }
        if state.model_state == ModelState::Ready
            && state.loaded_weights.as_ref() != Some(&state.config.weights)
        {
            message.push_str(" Сохранённые файлы ждут применения.");
        }

        if let Some(error) = &state.config_error {
            message.push_str(&format!(" Проверьте настройки. {error}"));
        } else if let Some(error) = &state.load_error {
            if state.model_state == ModelState::Ready {
                message.push_str(
                    " Выбранные веса не применены. Распознавание работает с указанной выше парой.",
                );
            } else {
                message.push_str(&format!(" Ошибка — {error}."));
            }
        }
        let route = state
            .download_route
            .map_or("Маршрут недоступен", download::RouteKind::label);
        message.push_str(&format!(
            " Маршрут загрузки (последняя проверка) — {route}."
        ));
        if state.storage_warning {
            message.push_str(" Не удалось завершить перенос весов. Проверьте файлы до удаления плагина и создания копии YaJarvis.");
        } else if state.weights_source == Some("собственные файлы") {
            message.push_str(
                " Файл больше 8 МиБ в папке данных помешает создать копию YaJarvis 0.11.8.",
            );
        } else if state.weights_source == Some("data/models.tmp") {
            message.push_str(" Веса не входят в резервную копию YaJarvis.");
        }
        if let Some(status) = &state.download_message {
            message.push(' ');
            message.push_str(status);
        }
        message.push_str(&format!(
            " Профиль Streaming — {}. Подсказок в словаре — {}.",
            tuning.quality.label(),
            tuning.dictionary.len()
        ));
        if let Some(stats) = &state.last_stream {
            let outcome = if let Some(us) = stats["end_us"].as_u64() {
                format!("результат готов за {:.1} мс после End", us as f64 / 1000.)
            } else {
                let reason = match stats["reason"].as_str() {
                    Some("host_cancel") => "отмена от YaJarvis",
                    Some("superseded") => "начался новый запрос",
                    Some("pcm_queue_overflow") => "очередь переполнена",
                    Some("final_timeout") => "истекло время ожидания",
                    Some("shutdown") => "плагин остановлен",
                    _ => "ошибка декодирования",
                };
                format!(
                    "{} во время {}",
                    reason,
                    if stats["stage"] == "end" {
                        "завершения"
                    } else {
                        "приёма звука"
                    }
                )
            };
            message.push_str(&format!(
                " Последний поток №{} — {}. Аудио {} мс, пик очереди {} мс.",
                stats["session"],
                outcome,
                stats["samples"].as_u64().unwrap_or(0) / 16,
                stats["queued_peak_ms"]
            ));
        }
        json!({ "message": message, "ready": state.model_state == ModelState::Ready, "last_stream":state.last_stream })
    }

    async fn check_download_route(&self) -> Value {
        let Some(context) = &self.1 else {
            return json!({"message": "Маршрут недоступен."});
        };
        let vpn_only = {
            let state = lock_state(&self.0);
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
            Err(error) => (None, error.message()),
        };
        let mut state = lock_state(&self.0);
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
        let mut state = lock_state(&self.0);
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
        if let Err(error) = config.weights.check_download() {
            return json!({"message": error});
        }
        state.download_route = None;
        state.download_message = Some("Проверяю локальные веса.".into());
        let provider = self.clone();
        let task = tokio::spawn(async move {
            let result = tokio::time::timeout(
                Duration::from_secs(260),
                provider.download_weights(&context, &config),
            )
            .await;
            let message = match result {
                Ok(Ok(message)) => message.to_owned(),
                Ok(Err(message)) => message,
                Err(_) => {
                    "Установка превысила лимит времени. Проверьте маршрут и повторите.".into()
                }
            };
            let mut state = lock_state(&provider.0);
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
    ) -> Result<&'static str, String> {
        let weights = config.weights.clone();
        let [data, vad] = context.dirs.clone();
        let cached = tokio::task::spawn_blocking(move || weights.verify(&data, &vad).is_ok())
            .await
            .map_err(|_| "Не удалось проверить локальные веса.")?;
        if !cached {
            let route = download::Route::query(&context.host, config.vpn_only)
                .await
                .map_err(download::DownloadError::message)?
                .kind();
            {
                let mut state = lock_state(&self.0);
                state.download_route = Some(route);
                state.download_message = Some("Скачиваю модель и VAD.".into());
            }
            download::install(
                &context.host,
                config.vpn_only,
                route,
                config.weights.clone(),
                context.dirs.clone(),
            )
            .await
            .map_err(download::DownloadError::message)?;
        }
        lock_state(&self.0).download_message =
            Some("Веса проверены. Ожидаю паузу между репликами.".into());
        for _ in 0..200 {
            let reload = {
                let mut state = lock_state(&self.0);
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
                    return Err("Декодер остановлен. Проверенные файлы сохранены.".into());
                }
                Self::queue_reload(&mut state).ok()
            };
            if let Some(result) = reload {
                return match result.await {
                    Ok(Ok(_)) => Ok("Стандартные веса применены. Распознавание готово."),
                    _ => Err(
                        "Файлы сохранены, но модель не загрузилась. Проверьте состояние и повторите применение.".into(),
                    ),
                };
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok("Веса сохранены. В паузе между репликами нажмите «Проверить и применить веса».")
    }

    fn queue_reload(
        state: &mut State,
    ) -> Result<oneshot::Receiver<Result<bool, LoadError>>, &'static str> {
        if state.active.is_some() || state.batch.is_some() || state.model_state.loading() {
            return Err("Дождитесь окончания распознавания или загрузки и повторите.");
        }
        let (reply, result) = oneshot::channel();
        if !state.worker.as_ref().is_some_and(|worker| {
            worker
                .try_send(Job::Reload(state.weights_revision, reply))
                .is_ok()
        }) {
            return Err("Декодер занят или остановлен. Повторите позже.");
        }
        state.model_state = ModelState::Checking;
        Ok(result)
    }

    async fn apply_weights(&self) -> Value {
        let result = {
            let mut state = lock_state(&self.0);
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
            Ok(Err(LoadError::SettingsChanged)) => {
                "Настройки изменились. Проверьте выбранные файлы и примените их снова.".into()
            }
            Ok(Err(error)) => {
                format!(
                    "Не удалось применить веса. {}. См. «Состояние TinyASR».",
                    error.code()
                )
            }
            Err(_) => "Декодер остановился во время загрузки.".into(),
        };
        json!({ "message": message })
    }

    async fn wait_for_model(&self, stream: bool) -> Result<(), String> {
        let loaded = {
            let state = lock_state(&self.0);
            if !state.model_state.loading() || (stream && state.config.tuning.mode == Mode::Wav) {
                return Ok(());
            }
            state.model_loaded.clone()
        };
        let notified = loaded.notified();
        if lock_state(&self.0).model_state.loading() {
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
        let mut state = lock_state(&self.0);
        if state.config.tuning.mode == Mode::Wav {
            return Ok(json!(stt::OpenReply::Unsupported));
        }
        check_model(&offer.model)?;
        if state.batch.is_some() || offer.session <= state.latest {
            return Err("busy_or_stale_session".into());
        }
        state.ready_worker()?;
        let language = state.language(&offer.language)?;
        let (send, input) = mpsc::channel(PCM_QUEUE);
        let progress = Arc::new(StreamProgress {
            session: offer.session,
            ..StreamProgress::default()
        });
        state
            .ready_worker()?
            .try_send(Job::Stream(
                input,
                progress.clone(),
                state.config.tuning.clone(),
                language,
            ))
            .map_err(|_| "decoder_busy")?;
        let session = offer.session;
        state.discard("superseded");
        state.latest = session;
        state.last_request = Some(("Streaming", language, state.config.tuning.clone()));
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
        let mut state = lock_state(&self.0);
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
                    state.discard("pcm_queue_overflow");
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
            let mut state = lock_state(&self.0);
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
            let mut state = lock_state(&self.0);
            if progress.cancelled.load(Ordering::Acquire)
                || !state
                    .active
                    .as_ref()
                    .is_some_and(|a| a.offer.session == end.session)
            {
                return Err("cancelled".into());
            }
            match &finished {
                Err(_) => state.discard("final_timeout"),
                Ok(Err(_)) => state.discard("decode_failed"),
                Ok(Ok(_)) => {
                    state.active.take();
                    let stats = json!({"event":"stt_final","mode":"stream","samples":end.samples,
                        "session":end.session,"queued_peak_ms":progress.peak.load(Ordering::Relaxed) / 16,
                        "end_us":begin.elapsed().as_micros()});
                    eprintln!("{stats}");
                    state.last_stream = Some(stats);
                }
            }
        }
        let text = finished.map_err(|_| "final_timeout")??;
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
            let mut state = lock_state(&self.0);
            if state.active.is_some() || state.batch.is_some() {
                return Err("decoder_busy".into());
            }
            state.ready_worker()?;
            let language = state.language(params["language"].as_str().unwrap_or(""))?;
            let tuning = state.config.tuning.clone();
            state
                .ready_worker()?
                .try_send(Job::Wav(
                    params,
                    reply,
                    cancelled.0.clone(),
                    tuning.clone(),
                    language,
                ))
                .map_err(|_| "decoder_busy")?;
            state.batch = Some(cancelled.0.clone());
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
        if cancelled.0.load(Ordering::Acquire) {
            return Err("cancelled".into());
        }
        Ok(json!({"text":result}))
    }

    async fn self_test(&self) -> Result<Value, String> {
        let (reply, result) = oneshot::channel();
        {
            let mut state = lock_state(&self.0);
            if state.active.is_some() || state.batch.is_some() {
                return Err("decoder_busy".into());
            }
            state
                .ready_worker()?
                .try_send(Job::SelfTest(reply))
                .map_err(|_| "decoder_busy")?;
            state.batch = Some(Arc::new(AtomicBool::new(false)));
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
        match method {
            stt::FEED => Box::pin(async move { self.feed(params) }),
            stt::OPEN => Box::pin(async move {
                let offer: stt::Open = read(params)?;
                if offer.supported() {
                    self.wait_for_model(true).await?;
                }
                self.open(offer)
            }),
            stt::END => Box::pin(self.end(params)),
            stt::CANCEL => Box::pin(async move {
                let req: stt::Cancel = read(params)?;
                let mut state = lock_state(&self.0);
                if state
                    .active
                    .as_ref()
                    .is_some_and(|a| a.offer.session == req.session)
                {
                    state.discard("host_cancel");
                }
                Ok(Value::Null)
            }),
            "stt.transcribe" => Box::pin(self.batch(params)),
            "panel.action" => Box::pin(async move {
                match params["action"].as_str() {
                    Some("weights-status") => Ok(self.weights_status()),
                    Some("apply-weights") => Ok(self.apply_weights().await),
                    Some("install-weights") => Ok(self.install_weights()),
                    Some("check-download-route") => Ok(self.check_download_route().await),
                    Some("self-test") => self.self_test().await,
                    _ => Err("unsupported_panel_action".into()),
                }
            }),
            "uninstall" => Box::pin(async move {
                self.stop();
                if let Some(ctx) = &self.1 {
                    let data = ctx.dirs[0].clone();
                    tokio::task::spawn_blocking(move || storage::uninstall(&data))
                        .await
                        .map_err(|_| "storage_worker_failed")?
                        .map_err(|_| "Не удалось убрать веса. Проверьте хранилище TinyASR.")?;
                }
                Ok(Value::Null)
            }),
            _ => Box::pin(async { Err("unsupported_method".into()) }),
        }
    }

    fn configure(&self, settings: Map<String, Value>) {
        let config = Config::read(&settings);
        let mut state = lock_state(&self.0);
        let changed = config.as_ref().map(|next| &next.weights) != Ok(&state.config.weights);
        if changed {
            state.weights_revision = state.weights_revision.wrapping_add(1);
            if state.model_state == ModelState::Ready {
                state.load_error = None;
            }
        }
        if changed || config.as_ref().map(|next| next.vpn_only) != Ok(state.config.vpn_only) {
            if let Some(task) = state.download_task.take() {
                task.abort();
                state.download_message = Some(
                    "Установка прервана после изменения настроек весов или VPN. Запустите её снова.".into(),
                );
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
        let mut state = lock_state(&self.0);
        state.shutdown(None);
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
    use crate::config::load_verified;
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use std::path::Path;
    use tinyasr::{Event, Online};

    #[test]
    fn init_returns_while_the_loader_is_delayed() {
        let (release, hold) = std_mpsc::channel::<()>();
        let started = Instant::now();
        let provider = Provider::start([PathBuf::new(), PathBuf::new()], &Map::new(), move || {
            let _ = hold.recv_timeout(Duration::from_secs(8));
        });
        assert!(started.elapsed() < Duration::from_secs(1));
        let state = lock_state(&provider.0);
        assert_eq!(state.ready_worker().unwrap_err(), "weights_loading");
        drop(state);
        provider.stop();
        release.send(()).unwrap();
    }

    #[tokio::test]
    #[ignore = "requires the verified TinyASR model files"]
    async fn stale_apply_keeps_the_original_model() {
        let dir = PathBuf::from(std::env::var_os("TINYASR_TEST_ASSETS").expect("model directory"));
        let provider = Provider::start([dir.clone(), dir], &Map::new(), || {});
        let wait_for = async |phase| {
            tokio::time::timeout(Duration::from_secs(45), async {
                while lock_state(&provider.0).model_state != phase {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("model phase was not reached")
        };
        wait_for(ModelState::Ready).await;
        provider.configure(read(json!({"storage":"custom"})).unwrap());
        let pending = Provider::queue_reload(&mut lock_state(&provider.0)).unwrap();
        wait_for(ModelState::Applying).await;
        provider
            .configure(read(json!({"asr_file":"absent.tzf","asr_sha256":"0".repeat(64)})).unwrap());
        assert!(matches!(
            pending.await.unwrap(),
            Err(LoadError::SettingsChanged)
        ));
        let state = lock_state(&provider.0);
        assert!(state.loaded_weights.as_ref() == Some(&Weights::default()));
        assert!(state.model_state == ModelState::Ready);
    }

    #[test]
    fn missing_model_does_not_report_pending_files() {
        let state = State {
            model_state: ModelState::Missing,
            ..State::default()
        };
        let provider = Provider(Arc::new(Mutex::new(state)), None);
        let status = provider.weights_status();
        assert!(
            !status["message"]
                .as_str()
                .unwrap()
                .contains("ждут применения")
        );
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

    fn ready_provider() -> (Provider, std_mpsc::Receiver<Job>) {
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
        (provider, jobs)
    }

    #[tokio::test]
    async fn cancel_during_end_never_transfers_text_to_the_next_turn() {
        let (provider, jobs) = ready_provider();
        provider.open(open(1)).unwrap();
        let Job::Stream(mut input, old, _, _) = jobs.try_recv().unwrap() else {
            panic!("expected stream")
        };
        provider
            .feed(json!({"session":1,"offset":0,"samples":1,"pcm":"AAA="}))
            .unwrap();
        let first = provider.clone();
        let pending =
            tokio::spawn(async move { first.end(json!({"session":1,"samples":1})).await });
        assert!(matches!(input.recv().await, Some(Input::Pcm(_))));
        let Some(Input::End(reply)) = input.recv().await else {
            panic!("expected End")
        };
        provider
            .request(stt::CANCEL, json!({"session":1}))
            .await
            .unwrap();
        let stats = provider.weights_status()["last_stream"].clone();
        assert_eq!(stats["reason"], "host_cancel");
        assert_eq!(stats["stage"], "end");
        assert!(old.cancelled.load(Ordering::Acquire));
        provider.open(open(2)).unwrap();
        let _ = reply.send(Ok("obsolete".into()));
        assert_eq!(pending.await.unwrap().unwrap_err(), "cancelled");
        provider
            .request(stt::CANCEL, json!({"session":1}))
            .await
            .unwrap();
        assert_eq!(
            provider
                .feed(json!({"session":2,"offset":0,"samples":1,"pcm":"AAA="}))
                .unwrap()["received"],
            1
        );
        assert!(!provider.weights_status().to_string().contains("obsolete"));
    }

    #[test]
    fn dictionary_and_profile_are_snapshotted_per_turn() {
        let (provider, jobs) = ready_provider();
        provider.configure(
            read(json!({"quality":"balanced","dictionary":"Кабинет, кабинет; Альфа Бета"}))
                .unwrap(),
        );
        provider.open(open(1)).unwrap();
        provider.configure(Map::new());
        let Job::Stream(_, _, tuning, _) = jobs.try_recv().unwrap() else {
            panic!("expected stream")
        };
        assert_eq!(tuning.quality, config::Quality::Balanced);
        assert_eq!(&*tuning.dictionary, &["кабинет", "альфа бета"]);
        assert!(!provider.weights_status().to_string().contains("кабинет"));
        for bad in [
            json!({"quality":"unknown"}),
            json!({"dictionary":"я".repeat(65)}),
            json!({"dictionary":(0..33).map(|n|n.to_string()).collect::<Vec<_>>().join(",")}),
            json!({"quiet_speech":"true"}),
            json!({"dictionary":"!!!"}),
        ] {
            assert!(Config::read(bad.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn failed_replacement_preserves_the_accepted_stream() {
        let (provider, _paused) = ready_provider();
        provider.open(open(1)).unwrap();
        assert_eq!(provider.open(open(2)).unwrap_err(), "decoder_busy");
        assert_eq!(
            provider
                .feed(json!({"session":1,"offset":0,"samples":1,"pcm":"AAA="}))
                .unwrap()["received"],
            1
        );
    }

    #[tokio::test]
    async fn worker_exit_releases_waiters() {
        let provider = Provider::start([PathBuf::new(), PathBuf::new()], &Map::new(), || {
            panic!("simulated loader failure");
        });
        provider.wait_for_model(false).await.unwrap();
        let state = lock_state(&provider.0);
        assert_eq!(state.ready_worker().unwrap_err(), "worker_stopped");
        assert!(state.model_state == ModelState::Failed);
    }

    #[tokio::test]
    async fn stop_cancels_pending_wav() {
        let (provider, jobs) = ready_provider();
        let queued = provider.clone();
        let batch = tokio::spawn(async move { queued.batch(json!({})).await });
        tokio::task::yield_now().await;
        let Job::Wav(_, reply, cancelled, _, _) = jobs.try_recv().expect("WAV was not queued")
        else {
            panic!("expected WAV")
        };
        provider.stop();
        assert!(cancelled.load(Ordering::Acquire));
        drop(reply);
        assert!(batch.await.unwrap().is_err());
        assert_eq!(provider.weights_status()["ready"], false);
    }

    #[test]
    fn full_queue_invalidates_only_the_old_session() {
        let (provider, jobs) = ready_provider();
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
