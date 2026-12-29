use config::{Config, MODEL, Tuning, Weights};
use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process, streaming_stt as stt};
use serde::de::DeserializeOwned;
use std::{
    fmt::{self, Write as _},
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
mod worker;
use worker::LoadError;

#[cfg(all(target_os = "linux", target_arch = "aarch64", target_env = "musl"))]
#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

const PCM_BLOCK: usize = 640;
const PCM_QUEUE: usize = 24;
// Stay well inside Classic's 2 s per-Feed deadline even if the worker stalls.
const PCM_WAIT: Duration = Duration::from_millis(750);

/// Panel precision is 0.1 ms. Keep the original microseconds in the RPC statistics.
struct Millis(u64);

impl fmt::Display for Millis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let tenths = self.0.saturating_add(50) / 100;
        write!(f, "{}.{}", tenths / 10, tenths % 10)
    }
}

type TextResult = Result<String, String>;
type TextReply = oneshot::Sender<Result<(String, Instant), String>>;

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
    Reload(u64, oneshot::Sender<Result<bool, LoadError>>),
    SelfTest(oneshot::Sender<bool>),
}

#[derive(Default)]
struct StreamProgress {
    session: u64,
    cancelled: AtomicBool,
    stopped: Notify,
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
    queue_wait: Duration,
    send: Option<mpsc::Sender<Input>>,
    progress: Arc<StreamProgress>,
}

impl Drop for Active {
    fn drop(&mut self) {
        self.progress.cancelled.store(true, Ordering::Release);
        self.progress.stopped.notify_waiters();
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
    self_testing: bool,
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
    last_request: Option<(&'static str, usize)>,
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
                "samples":active.received, "reason":reason, "queue_wait_us":active.queue_wait.as_micros(),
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
        self.self_testing = false;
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

    #[cold]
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
        let tuning = &state.config.tuning;
        let _ = write!(
            message,
            " Потоки для следующей реплики — {}. Пауза TinyASR — {} мс.",
            tuning.threads, tuning.pause_ms
        );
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
        let _ = write!(
            message,
            " TinyASR {}. Язык следующей реплики — {:?}.",
            env!("CARGO_PKG_VERSION"),
            tuning.language,
        );
        if let Some((language, threads)) = &state.last_request {
            let _ = write!(
                message,
                " Последний запрос получен через Streaming, язык {language}, потоки {threads}."
            );
        }
        if state.model_state == ModelState::Ready
            && state.loaded_weights.as_ref() != Some(&state.config.weights)
        {
            message.push_str(" Сохранённые файлы ждут применения.");
        }

        if let Some(error) = &state.config_error {
            let _ = write!(message, " Проверьте настройки. {error}");
        } else if let Some(error) = &state.load_error {
            if state.model_state == ModelState::Ready {
                message.push_str(
                    " Выбранные веса не применены. Распознавание работает с указанной выше парой.",
                );
            } else {
                let _ = write!(message, " Ошибка — {error}.");
            }
        }
        let route = state
            .download_route
            .map_or("Маршрут недоступен", download::RouteKind::label);
        let _ = write!(message, " Маршрут загрузки (последняя проверка) — {route}.");
        if state.storage_warning {
            message.push_str(" Не удалось завершить перенос весов. Проверьте файлы до удаления плагина и создания копии YaJarvis.");
        } else if state.weights_source == Some("собственные файлы") {
            message.push_str(" Файл больше 8 МиБ в папке данных помешает создать копию YaJarvis.");
        } else if state.weights_source == Some("data/models.tmp") {
            message.push_str(" Веса не входят в резервную копию YaJarvis.");
        }
        if let Some(status) = &state.download_message {
            message.push(' ');
            message.push_str(status);
        }
        let _ = write!(
            message,
            " Профиль Streaming — {}. Подсказок в словаре — {}.",
            tuning.quality.label(),
            tuning.dictionary.len()
        );
        if let Some(stats) = &state.last_stream {
            let _ = write!(message, " Последний поток №{} — ", stats["session"]);
            if let Some(us) = stats["end_us"].as_u64() {
                let before = stats["before_flush_us"].as_u64().unwrap_or_default();
                let _ = write!(
                    message,
                    "после конца записи до результата {} мс, из них до начала финальной обработки {} мс",
                    Millis(us),
                    Millis(before)
                );
            } else {
                let reason = match stats["reason"].as_str() {
                    Some("host_cancel") => "отмена от YaJarvis",
                    Some("superseded") => "начался новый запрос",
                    Some("pcm_queue_overflow") => "декодер не успел освободить очередь",
                    Some("final_timeout") => "истекло время ожидания",
                    Some("shutdown") => "плагин остановлен",
                    _ => "ошибка декодирования",
                };
                let _ = write!(
                    message,
                    "{} во время {}",
                    reason,
                    if stats["stage"] == "end" {
                        "завершения"
                    } else {
                        "приёма звука"
                    }
                );
            }
            let _ = write!(
                message,
                ". Аудио {} мс, пик очереди {} мс.",
                stats["samples"].as_u64().unwrap_or(0) / 16,
                stats["queued_peak_ms"]
            );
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
        if state.active.is_some() || state.self_testing || state.model_state.loading() {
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

    async fn wait_for_model(&self) -> Result<(), String> {
        let loaded = {
            let state = lock_state(&self.0);
            if !state.model_state.loading() {
                return Ok(());
            }
            state.model_loaded.clone()
        };
        let notified = loaded.notified();
        if lock_state(&self.0).model_state.loading() {
            // The host allows two seconds for stream.open. Reserve time for the reply.
            tokio::time::timeout(Duration::from_millis(1400), notified)
                .await
                .map_err(|_| "weights_loading")?;
        }
        Ok(())
    }

    fn open(&self, offer: stt::Open) -> Result<Value, String> {
        if !offer.supported() {
            return Err("unsupported_stream_offer".into());
        }
        let mut state = lock_state(&self.0);
        check_model(&offer.model)?;
        if state.self_testing || offer.session <= state.latest {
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
        state.last_request = Some((language, state.config.tuning.threads));
        state.active = Some(Active {
            offer,
            received: 0,
            pending: Vec::with_capacity(PCM_BLOCK),
            queue_wait: Duration::ZERO,
            send: Some(send),
            progress,
        });
        Ok(json!(stt::OpenReply::Ready {
            session,
            version: stt::VERSION
        }))
    }

    async fn feed(&self, params: Value) -> Result<Value, String> {
        let frame: stt::Audio = read(params)?;
        let (pcm, send, progress, blocks) = {
            let state = lock_state(&self.0);
            let active = state.active.as_ref().ok_or("unknown_session")?;
            let pcm = frame.decode(&active.offer, active.received)?;
            let send = active.send.as_ref().ok_or("already_finalizing")?;
            let blocks = (active.pending.len() + pcm.len()) / PCM_BLOCK;
            (pcm, send.clone(), active.progress.clone(), blocks)
        };

        // Reserve the entire frame before consuming any of it. The decoder
        // can catch up without holding the state lock or blocking Cancel.
        let mut waited = Duration::ZERO;
        let permits = match send.try_reserve_many(blocks) {
            Ok(permits) => Ok(permits),
            Err(mpsc::error::TrySendError::Closed(_)) => Err("decoder_stopped"),
            Err(mpsc::error::TrySendError::Full(_)) => {
                let started = Instant::now();
                let stopped = progress.stopped.notified();
                if progress.cancelled.load(Ordering::Acquire) {
                    return Err("cancelled".into());
                }
                let result = tokio::select! {
                    _ = stopped => return Err("cancelled".into()),
                    result = tokio::time::timeout(PCM_WAIT, send.reserve_many(blocks)) => result,
                };
                waited = started.elapsed();
                match result {
                    Ok(Ok(permits)) => Ok(permits),
                    Ok(Err(_)) => Err("decoder_stopped"),
                    Err(_) => Err("pcm_queue_overflow"),
                }
            }
        };

        // RPCs may run concurrently. A late Feed must never affect a new
        // stream, duplicate a frame or race an already accepted End.
        let mut state = lock_state(&self.0);
        let active = state
            .active
            .as_mut()
            .filter(|a| a.offer.session == frame.session && a.send.is_some())
            .ok_or("cancelled")?;
        if active.received != frame.offset {
            return Err("unexpected_offset_or_session".into());
        }
        active.queue_wait += waited;
        let permits = match permits {
            Ok(permits) => permits,
            Err(reason) => {
                state.discard(reason);
                return Err(reason.into());
            }
        };
        let mut rest = pcm.as_slice();
        for permit in permits {
            let (head, tail) = rest.split_at(PCM_BLOCK - active.pending.len());
            active.pending.extend_from_slice(head);
            rest = tail;
            let block = std::mem::replace(&mut active.pending, Vec::with_capacity(PCM_BLOCK));
            progress.enqueue(PCM_BLOCK);
            permit.send(Input::Pcm(block));
        }
        active.pending.extend_from_slice(rest);
        active.received += frame.samples;
        Ok(json!(stt::Ack {
            session: frame.session,
            received: active.received
        }))
    }

    async fn end(&self, params: Value) -> Result<Value, String> {
        let end: stt::End = read(params)?;
        let begin = Instant::now();
        let (send, progress, tail, queue_wait) = {
            let mut state = lock_state(&self.0);
            let active = state.active.as_mut().ok_or("unknown_session")?;
            if active.offer.session != end.session || active.received != end.samples {
                return Err("invalid_end".into());
            }
            (
                active.send.take().ok_or("already_finalizing")?,
                active.progress.clone(),
                std::mem::take(&mut active.pending),
                active.queue_wait,
            )
        };
        let (reply, result) = oneshot::channel();
        let finished = tokio::time::timeout(std::time::Duration::from_millis(3800), async {
            if !tail.is_empty() {
                let permit = send.reserve().await.map_err(|_| "cancelled")?;
                progress.enqueue(tail.len());
                permit.send(Input::Pcm(tail));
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
                Ok(Ok((_, finish_started))) => {
                    state.active.take();
                    let stats = json!({"event":"stt_final","mode":"stream","samples":end.samples,
                        "session":end.session,"queued_peak_ms":progress.peak.load(Ordering::Relaxed) / 16,
                        "queue_wait_us":queue_wait.as_micros(),
                        "before_flush_us":finish_started.duration_since(begin).as_micros(),
                        "end_us":begin.elapsed().as_micros()});
                    eprintln!("{stats}");
                    state.last_stream = Some(stats);
                }
            }
        }
        let (text, _) = finished.map_err(|_| "final_timeout")??;
        Ok(json!(stt::Final {
            session: end.session,
            samples: end.samples,
            text
        }))
    }

    async fn self_test(&self) -> Result<Value, String> {
        let (reply, result) = oneshot::channel();
        {
            let mut state = lock_state(&self.0);
            if state.active.is_some() || state.self_testing {
                return Err("decoder_busy".into());
            }
            state
                .ready_worker()?
                .try_send(Job::SelfTest(reply))
                .map_err(|_| "decoder_busy")?;
            state.self_testing = true;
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
            stt::FEED => Box::pin(self.feed(params)),
            stt::OPEN => Box::pin(async move {
                let offer: stt::Open = read(params)?;
                if offer.supported() {
                    self.wait_for_model().await?;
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
    fn panel_rounds_times_without_changing_stream_statistics() {
        assert_eq!(Millis(49).to_string(), "0.0");
        assert_eq!(Millis(50).to_string(), "0.1");
        assert_eq!(Millis(999_999).to_string(), "1000.0");
        let stats = json!({"session":5, "end_us":123456, "before_flush_us":937, "samples":32000, "queued_peak_ms":240});
        let state = State {
            last_stream: Some(stats.clone()),
            ..State::default()
        };
        let provider = Provider(Arc::new(Mutex::new(state)), None);
        let status = provider.weights_status();
        let message = status["message"].as_str().unwrap();
        assert!(message.contains("до результата 123.5 мс"));
        assert!(message.contains("до начала финальной обработки 0.9 мс"));
        assert!(message.contains("Аудио 2000 мс, пик очереди 240 мс."));
        assert_eq!(status["last_stream"], stats);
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
    fn only_settled_standalone_stop_can_skip_padding_at_end() {
        let dir = PathBuf::from(std::env::var_os("TINYASR_TEST_ASSETS").expect("model directory"));
        let models = load_verified(Weights::default().verify(&dir, &dir).unwrap()).unwrap();
        let samples = |bytes: &[u8]| -> Vec<f32> {
            bytes
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0)
                .collect()
        };
        let stop = samples(include_bytes!("../tests/fixtures/stop.pcm"));
        let continuation = samples(include_bytes!("../tests/fixtures/daylight-stars.pcm"));
        for (quiet_ms, more, eligible) in
            [(800, false, true), (400, false, false), (800, true, false)]
        {
            let mut decoder = Online::for_utterance(&models, "ru", 24).unwrap();
            for block in stop.chunks(PCM_BLOCK) {
                assert!(decoder.push(block).is_empty());
            }
            assert!(decoder.push(&vec![0.; quiet_ms * 16]).is_empty());
            if more {
                assert!(decoder.push(&continuation).is_empty());
            }
            let mut matched = false;
            let words = decoder.finish_utterance(|word| {
                matched = speech::is_isolated_stop(word);
                matched
            });
            assert_eq!(matched && !decoder.uncertain(), eligible);
            if more {
                assert!(words.len() > 1);
                assert!(words.last().unwrap().text.starts_with("зв"));
            } else {
                assert!(words[0].text.starts_with("Стоп"));
            }
        }
    }

    #[test]
    #[ignore = "requires the verified TinyASR model files"]
    fn commit_only_preserves_words_boundaries_and_positions() {
        let dir = PathBuf::from(std::env::var_os("TINYASR_TEST_ASSETS").expect("model directory"));
        let models = load_verified(Weights::default().verify(&dir, &dir).unwrap()).unwrap();
        let bytes = include_bytes!("../tests/fixtures/daylight-stars.pcm");
        assert!(bytes.len().is_multiple_of(2));
        let pcm: Vec<i16> = bytes
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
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
            .await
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
        let _ = reply.send(Ok(("obsolete".into(), Instant::now())));
        assert_eq!(pending.await.unwrap().unwrap_err(), "cancelled");
        provider
            .request(stt::CANCEL, json!({"session":1}))
            .await
            .unwrap();
        assert_eq!(
            provider
                .feed(json!({"session":2,"offset":0,"samples":1,"pcm":"AAA="}))
                .await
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

    #[tokio::test]
    async fn failed_replacement_preserves_the_accepted_stream() {
        let (provider, _paused) = ready_provider();
        provider.open(open(1)).unwrap();
        assert_eq!(provider.open(open(2)).unwrap_err(), "decoder_busy");
        assert_eq!(
            provider
                .feed(json!({"session":1,"offset":0,"samples":1,"pcm":"AAA="}))
                .await
                .unwrap()["received"],
            1
        );
    }

    #[tokio::test]
    async fn worker_exit_releases_waiters() {
        let provider = Provider::start([PathBuf::new(), PathBuf::new()], &Map::new(), || {
            panic!("simulated loader failure");
        });
        provider.wait_for_model().await.unwrap();
        let state = lock_state(&provider.0);
        assert_eq!(state.ready_worker().unwrap_err(), "worker_stopped");
        assert!(state.model_state == ModelState::Failed);
    }

    async fn fill_queue(
        provider: &Provider,
        jobs: &std_mpsc::Receiver<Job>,
    ) -> (mpsc::Receiver<Input>, Arc<StreamProgress>) {
        provider.open(open(1)).unwrap();
        let Job::Stream(input, old, _, _) = jobs.try_recv().unwrap() else {
            panic!("expected stream");
        };
        for i in 0..PCM_QUEUE {
            let frame =
                stt::Audio::from_pcm(1, (i * PCM_BLOCK) as u32, &[i as i16; PCM_BLOCK]).unwrap();
            provider.request(stt::FEED, json!(frame)).await.unwrap();
        }
        (input, old)
    }

    #[tokio::test]
    async fn burst_waits_for_the_whole_frame_and_preserves_pcm() {
        let (provider, jobs) = ready_provider();
        let (mut input, progress) = fill_queue(&provider, &jobs).await;
        let offset = (PCM_QUEUE * PCM_BLOCK) as u32;
        let tail = stt::Audio::from_pcm(1, offset, &[41; 321]).unwrap();
        provider.request(stt::FEED, json!(tail)).await.unwrap();
        let next = stt::Audio::from_pcm(1, offset + 321, &[42; 1599]).unwrap();
        let mut pending = provider.request(stt::FEED, json!(next));
        let mut received = Vec::new();
        for _ in 0..3 {
            assert!(
                tokio::time::timeout(Duration::from_millis(5), &mut pending)
                    .await
                    .is_err()
            );
            let Some(Input::Pcm(samples)) = input.recv().await else {
                panic!("expected audio")
            };
            progress.dequeue(samples.len());
            received.extend(samples);
        }
        let ack = pending
            .await
            .expect("a short burst must not cancel the stream");
        assert_eq!(ack["received"], offset + 1920);
        while let Ok(Input::Pcm(samples)) = input.try_recv() {
            progress.dequeue(samples.len());
            received.extend(samples);
        }
        let mut expected = Vec::new();
        for i in 0..PCM_QUEUE {
            expected.extend([i as i16; PCM_BLOCK]);
        }
        expected.extend([41; 321]);
        expected.extend([42; 1599]);
        assert_eq!(received, expected);
        assert_eq!(progress.queued.load(Ordering::Relaxed), 0);
        assert_eq!(progress.peak.load(Ordering::Relaxed), PCM_QUEUE * PCM_BLOCK);
    }

    #[tokio::test]
    async fn cancellation_wakes_a_blocked_feed_and_spares_the_next_stream() {
        let (provider, jobs) = ready_provider();
        let (_paused, _) = fill_queue(&provider, &jobs).await;
        let frame =
            stt::Audio::from_pcm(1, (PCM_QUEUE * PCM_BLOCK) as u32, &[0; PCM_BLOCK]).unwrap();
        let mut pending = provider.request(stt::FEED, json!(frame));
        assert!(
            tokio::time::timeout(Duration::from_millis(5), &mut pending)
                .await
                .is_err()
        );
        provider
            .request(stt::CANCEL, json!({"session":1}))
            .await
            .unwrap();
        provider.open(open(2)).unwrap();
        let result = tokio::time::timeout(Duration::from_millis(100), pending)
            .await
            .unwrap();
        assert_eq!(result.unwrap_err(), "cancelled");
        let fresh = stt::Audio::from_pcm(2, 0, &[1; PCM_BLOCK]).unwrap();
        assert_eq!(
            provider.request(stt::FEED, json!(fresh)).await.unwrap()["received"],
            PCM_BLOCK
        );
    }

    #[tokio::test]
    async fn stalled_decoder_invalidates_only_the_old_session() {
        let (provider, jobs) = ready_provider();
        let (_paused, old) = fill_queue(&provider, &jobs).await;
        let frame = stt::Audio::from_pcm(1, 0, &[0; PCM_BLOCK]).unwrap().pcm;
        let failed = provider
            .feed(json!({"session":1,"offset":PCM_QUEUE*PCM_BLOCK,
                                         "samples":PCM_BLOCK,"pcm":frame}))
            .await;
        assert_eq!(failed.unwrap_err(), "pcm_queue_overflow");
        assert!(old.cancelled.load(Ordering::Acquire));
        assert_eq!(old.queued.load(Ordering::Relaxed), PCM_QUEUE * PCM_BLOCK);
        assert!(provider.open(open(1)).is_err());
        provider.open(open(2)).unwrap();
        assert_eq!(
            provider
                .feed(json!({"session":1,"offset":0,"samples":PCM_BLOCK,"pcm":frame}))
                .await
                .unwrap_err(),
            "unexpected_offset_or_session"
        );
        assert_eq!(
            provider
                .feed(json!({"session":2,"offset":0,"samples":PCM_BLOCK,"pcm":frame}))
                .await
                .unwrap()["received"],
            PCM_BLOCK
        );
    }
}
