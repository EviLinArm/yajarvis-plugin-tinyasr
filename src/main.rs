use base64::{Engine as _, engine::general_purpose::STANDARD};
use config::{Config, Tuning, VAD_STEP_MS, Weights, load_verified};
use jarvis_plugin_sdk::{Map, Plugin, Response, Value, json, process, streaming_stt as stt};
use serde::de::DeserializeOwned;
use std::{
    io,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self as std_mpsc, SyncSender},
    },
    time::Instant,
};
use tinyasr::{Event, Models, Online};
use tokio::sync::{mpsc, oneshot};

mod config;
#[allow(dead_code)]
mod wav;

#[cfg(all(target_os = "linux", target_arch = "aarch64", target_env = "musl"))]
#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

const MODEL: &str = "en-ru-uk";
const PCM_BLOCK: usize = 640;
const PCM_QUEUE: usize = 24;

type TextResult = Result<String, String>;
type TextReply = oneshot::Sender<TextResult>;

enum Input {
    Pcm(Vec<i16>),
    End(TextReply),
}

enum Job {
    Stream(mpsc::Receiver<Input>, Arc<AtomicBool>, Tuning),
    Wav(Value, TextReply, Tuning),
    Reload(Weights, oneshot::Sender<Result<bool, String>>),
}

struct Active {
    offer: stt::Open,
    received: u32,
    pending: Vec<i16>,
    send: Option<mpsc::Sender<Input>>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for Active {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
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
    load_error: Option<String>,
    reloading: bool,
}

impl State {
    fn ready_worker(&self) -> Result<&SyncSender<Job>, String> {
        if self.reloading {
            return Err("weights_loading".into());
        }
        self.worker
            .as_ref()
            .filter(|_| self.loaded_weights.is_some())
            .ok_or_else(|| self.load_error.clone().unwrap_or_else(|| "stopped".into()))
    }
}

struct Provider(Arc<Mutex<State>>);

fn read<T: DeserializeOwned>(params: Value) -> Result<T, String> {
    serde_json::from_value(params).map_err(|_| "invalid_request".into())
}

fn check_model(model: &str, language: &str) -> Result<(), String> {
    if !model.is_empty() && model != MODEL {
        return Err("unsupported_model".into());
    }
    if !matches!(language, "" | "ru" | "ru-RU" | "ru_RU") {
        return Err("unsupported_language".into());
    }
    Ok(())
}

struct Loaded {
    models: Models,
    weights: Weights,
    threads: usize,
}

impl Loaded {
    fn new(paths: [PathBuf; 2], weights: Weights) -> Result<Self, String> {
        Ok(Self {
            models: load_verified(paths)?,
            weights,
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
) -> Result<bool, String> {
    let paths = weights.verify(&dirs[0], &dirs[1])?;
    if loaded
        .as_ref()
        .is_some_and(|loaded| loaded.weights == weights)
    {
        return Ok(false);
    }
    // Keep only one recognizer in memory on Lite 1, including during a rollback.
    let previous = loaded.take().map(|loaded| loaded.weights);
    match Loaded::new(paths, weights) {
        Ok(next) => {
            *loaded = Some(next);
            Ok(true)
        }
        Err(error) => {
            if let Some(old) = previous {
                let restored = old
                    .verify(&dirs[0], &dirs[1])
                    .and_then(|paths| Loaded::new(paths, old));
                *loaded =
                    Some(restored.map_err(|_| format!("{error}; previous_weights_unavailable"))?);
            }
            Err(error)
        }
    }
}

struct Decode<'m> {
    online: Online<'m>,
    text: String,
    time: std::time::Duration,
    samples: usize,
    tuning: Tuning,
}

impl<'m> Decode<'m> {
    fn new(models: &'m Models, tuning: Tuning) -> Result<Self, String> {
        Ok(Self {
            online: Online::with_pause(models, "ru", tuning.pause_ms / VAD_STEP_MS)?,
            text: String::new(),
            time: Default::default(),
            samples: 0,
            tuning,
        })
    }

    fn append(&mut self, events: Vec<Event>) {
        for event in events {
            if let Event::Commit(words) = event {
                for word in words {
                    if !self.text.is_empty() && !word.join {
                        self.text.push(' ');
                    }
                    self.text.push_str(&word.text);
                }
            }
        }
    }

    fn push(&mut self, pcm: &[i16]) {
        let start = Instant::now();
        let mut floats = [0.0; PCM_BLOCK];
        for block in pcm.chunks(floats.len()) {
            for (dst, &sample) in floats.iter_mut().zip(block) {
                *dst = f32::from(sample) / 32768.0;
            }
            let events = self.online.push(&floats[..block.len()]);
            self.append(events);
        }
        self.samples += pcm.len();
        self.time += start.elapsed();
    }

    fn finish(mut self) -> TextResult {
        let start = Instant::now();
        let events = self.online.finish();
        self.append(events);
        self.time += start.elapsed();
        eprintln!(
            "{}",
            json!({"event":"stt_done","samples":self.samples,"decode_us":self.time.as_micros(),
                   "threads":self.tuning.threads,"vad_pause_ms":self.tuning.pause_ms})
        );
        if self.text.len() > stt::MAX_TEXT_BYTES {
            Err("transcript_limit".into())
        } else {
            Ok(self.text)
        }
    }
}

fn stream_job(
    models: &Models,
    mut input: mpsc::Receiver<Input>,
    cancelled: &AtomicBool,
    tuning: Tuning,
) {
    let Ok(mut decoder) = Decode::new(models, tuning) else {
        return;
    };
    while let Some(message) = input.blocking_recv() {
        if cancelled.load(Ordering::Acquire) {
            return;
        }
        match message {
            Input::Pcm(pcm) => decoder.push(&pcm),
            Input::End(reply) => {
                let result = decoder.finish();
                if !cancelled.load(Ordering::Acquire) {
                    let _ = reply.send(result);
                }
                return;
            }
        }
    }
}

fn batch_job(models: &Models, request: &Value, tuning: Tuning) -> TextResult {
    check_model(
        request["model"].as_str().unwrap_or(""),
        request["language"].as_str().unwrap_or(""),
    )?;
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
    let pcm = wav::parse(&bytes)?;
    if pcm.len() > stt::MAX_SAMPLES as usize {
        return Err("wav_limit".into());
    }
    let mut decoder = Decode::new(models, tuning)?;
    decoder.push(&pcm);
    decoder.finish()
}

impl Provider {
    fn new(dirs: [PathBuf; 2], settings: &Map<String, Value>) -> Self {
        let begin = Instant::now();
        let (config, config_error) = match Config::read(settings) {
            Ok(config) => (config, None),
            Err(error) => (Config::default(), Some(error)),
        };
        let mut loaded = None;
        let load_error = reload(&mut loaded, &dirs, config.weights.clone()).err();
        if load_error.is_some() && config.weights != Weights::default() {
            let _ = reload(&mut loaded, &dirs, Weights::default());
        }
        let threads = config.tuning.threads;
        let loaded_weights = loaded.as_mut().map(|loaded| {
            loaded.set_threads(threads);
            loaded.weights.clone()
        });
        let state = Arc::new(Mutex::new(State {
            config,
            config_error,
            loaded_weights,
            load_error,
            ..State::default()
        }));
        let (worker, work) = std_mpsc::sync_channel(1);
        let shared = Arc::downgrade(&state);
        let started = std::thread::Builder::new()
            .name("tinyasr-decode".into())
            .spawn(move || {
                while let Ok(job) = work.recv() {
                    match job {
                        Job::Stream(input, cancelled, tuning) => {
                            if let Some(loaded) = loaded.as_mut() {
                                loaded.set_threads(tuning.threads);
                                stream_job(&loaded.models, input, &cancelled, tuning);
                            }
                        }
                        Job::Wav(params, reply, tuning) => {
                            let text = loaded
                                .as_mut()
                                .ok_or_else(|| "weights_not_loaded".into())
                                .and_then(|loaded| {
                                    loaded.set_threads(tuning.threads);
                                    batch_job(&loaded.models, &params, tuning)
                                });
                            if let Some(state) = shared.upgrade() {
                                state.lock().unwrap().batch = false;
                            }
                            let _ = reply.send(text);
                        }
                        Job::Reload(weights, reply) => {
                            let result = reload(&mut loaded, &dirs, weights);
                            if let Some(state) = shared.upgrade() {
                                let mut state = state.lock().unwrap();
                                state.reloading = false;
                                state.loaded_weights =
                                    loaded.as_ref().map(|loaded| loaded.weights.clone());
                                state.load_error = result.as_ref().err().cloned();
                            }
                            let _ = reply.send(result);
                        }
                    }
                }
            });
        {
            let mut state = state.lock().unwrap();
            if started.is_ok() {
                state.worker = Some(worker);
            } else {
                state.loaded_weights = None;
                state.load_error = Some("worker_start_failed".into());
            }
            if state.loaded_weights.is_some() {
                eprintln!(
                    "{}",
                    json!({"event":"stt_ready","model":MODEL,"language":"ru",
                                       "threads":threads,"load_ms":begin.elapsed().as_millis()})
                );
            } else {
                eprintln!(
                    "{}",
                    json!({"event":"stt_unavailable","reason":state.load_error})
                );
            }
        }
        Self(state)
    }

    fn weights_status(&self) -> Value {
        let state = self.0.lock().unwrap();
        let mut message = match &state.loaded_weights {
            Some(weights) => {
                let (asr, vad) = weights.names();
                format!("Активные веса — {asr} и {vad}.")
            }
            None => "Веса не загружены.".into(),
        };
        let tuning = state.config.tuning;
        message.push_str(&format!(
            " Потоки для следующей реплики — {}. Пауза TinyASR — {} мс.",
            tuning.threads, tuning.pause_ms
        ));
        if state.reloading {
            message.push_str(" Проверяю и загружаю веса.");
        } else if state.loaded_weights.as_ref() != Some(&state.config.weights) {
            message.push_str(" Сохранённые файлы ждут применения.");
        }
        if let Some(error) = state.config_error.as_ref().or(state.load_error.as_ref()) {
            message.push_str(&format!(" Ошибка — {error}."));
        }
        json!({ "message": message })
    }

    async fn apply_weights(&self) -> Value {
        let (reply, result) = oneshot::channel();
        {
            let mut state = self.0.lock().unwrap();
            if let Some(error) = &state.config_error {
                return json!({ "message": error });
            }
            if state.active.is_some() || state.batch || state.reloading {
                return json!({ "message": "Дождитесь окончания распознавания или загрузки и повторите." });
            }
            let job = Job::Reload(state.config.weights.clone(), reply);
            if !state
                .worker
                .as_ref()
                .is_some_and(|worker| worker.try_send(job).is_ok())
            {
                return json!({ "message": "Декодер занят или остановлен. Повторите позже." });
            }
            state.reloading = true;
        }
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

    fn open(&self, params: Value) -> Result<Value, String> {
        let offer: stt::Open = read(params)?;
        if !offer.supported() {
            return Ok(json!(stt::OpenReply::Unsupported));
        }
        check_model(&offer.model, &offer.language)?;
        let mut state = self.0.lock().unwrap();
        if state.batch || offer.session <= state.latest {
            return Err("busy_or_stale_session".into());
        }
        state.ready_worker()?;
        state.active.take();
        let (send, input) = mpsc::channel(PCM_QUEUE);
        let cancelled = Arc::new(AtomicBool::new(false));
        state
            .ready_worker()?
            .try_send(Job::Stream(input, cancelled.clone(), state.config.tuning))
            .map_err(|_| "decoder_busy")?;
        let session = offer.session;
        state.latest = session;
        state.active = Some(Active {
            offer,
            received: 0,
            pending: Vec::with_capacity(PCM_BLOCK),
            send: Some(send),
            cancelled,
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
                if send.try_send(Input::Pcm(block)).is_err() {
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
        let (send, cancelled, tail) = {
            let mut state = self.0.lock().unwrap();
            let active = state.active.as_mut().ok_or("unknown_session")?;
            if active.offer.session != end.session || active.received != end.samples {
                return Err("invalid_end".into());
            }
            (
                active.send.take().ok_or("already_finalizing")?,
                active.cancelled.clone(),
                std::mem::take(&mut active.pending),
            )
        };
        let (reply, result) = oneshot::channel();
        let finished = tokio::time::timeout(std::time::Duration::from_millis(3800), async {
            if !tail.is_empty() {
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
            if cancelled.load(Ordering::Acquire)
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
        Ok(json!(stt::Final {
            session: end.session,
            samples: end.samples,
            text
        }))
    }

    async fn batch(&self, params: Value) -> Result<Value, String> {
        let (reply, result) = oneshot::channel();
        {
            let mut state = self.0.lock().unwrap();
            if state.active.is_some() || state.batch {
                return Err("decoder_busy".into());
            }
            state
                .ready_worker()?
                .try_send(Job::Wav(params, reply, state.config.tuning))
                .map_err(|_| "decoder_busy")?;
            state.batch = true;
        }
        let result = result.await;
        Ok(json!({"text":result.map_err(|_| "worker_stopped")??}))
    }
}

impl Plugin for Provider {
    fn request(&self, method: &str, params: Value) -> Response<'_> {
        let method = method.to_owned();
        Box::pin(async move {
            match method.as_str() {
                stt::OPEN => self.open(params),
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
        state.active.take();
        state.worker.take();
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
    process::serve_rpc(move |init, _| Ok(Box::new(Provider::new([dir, vad], &init.settings)))).await
}
