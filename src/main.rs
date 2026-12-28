use base64::{Engine as _, engine::general_purpose::STANDARD};
use jarvis_plugin_sdk::{Plugin, Response, Value, json, process, streaming_stt as stt};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self as std_mpsc, SyncSender},
    },
    time::Instant,
};
use tinyasr::{Event, Models, Online};
use tokio::sync::{mpsc, oneshot};

#[allow(dead_code)]
mod wav;

#[cfg(all(target_os = "linux", target_arch = "aarch64", target_env = "musl"))]
#[global_allocator]
static ALLOCATOR: dlmalloc::GlobalDlmalloc = dlmalloc::GlobalDlmalloc;

const MODEL: &str = "en-ru-uk";
const ASSETS: [(&str, &str); 2] = [
    (
        "en-ru-uk.tzf",
        "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69",
    ),
    (
        "silero_vad.onnx",
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    ),
];
const PCM_BLOCK: usize = 640;
const PCM_QUEUE: usize = 24;

type TextResult = Result<String, String>;
type TextReply = oneshot::Sender<TextResult>;

enum Input {
    Pcm(Vec<i16>),
    End(TextReply),
}

enum Job {
    Stream(mpsc::Receiver<Input>, Arc<AtomicBool>),
    Wav(Value, TextReply),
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
    load_error: Option<String>,
}

struct Provider(Mutex<State>);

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

fn load(dir: &Path, vad_dir: &Path) -> Result<Models, String> {
    for ((name, expected), parent) in ASSETS.into_iter().zip([dir, vad_dir]) {
        let mut src =
            File::open(parent.join(name)).map_err(|_| format!("missing_weights: {name}"))?;
        let mut sha = Sha256::new();
        io::copy(&mut src, &mut sha).map_err(|_| format!("unreadable_weights: {name}"))?;
        if format!("{:x}", sha.finalize()) != expected {
            return Err(format!("bad_weight_hash: {name}"));
        }
    }
    let mut models = Models::load_file(dir.join(ASSETS[0].0), vad_dir.join(ASSETS[1].0))
        .map_err(|_| "model_load_failed")?;
    models.set_threads(2);
    Ok(models)
}

struct Decode<'m> {
    online: Online<'m>,
    text: String,
    time: std::time::Duration,
    samples: usize,
}

impl<'m> Decode<'m> {
    fn new(models: &'m Models) -> Result<Self, String> {
        Ok(Self {
            online: Online::new(models, "ru")?,
            text: String::new(),
            time: Default::default(),
            samples: 0,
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
            json!({"event":"stt_done","samples":self.samples,"decode_us":self.time.as_micros()})
        );
        if self.text.len() > stt::MAX_TEXT_BYTES {
            Err("transcript_limit".into())
        } else {
            Ok(self.text)
        }
    }
}

fn stream_job(models: &Models, mut input: mpsc::Receiver<Input>, cancelled: &AtomicBool) {
    let Ok(mut decoder) = Decode::new(models) else {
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

fn batch_job(models: &Models, request: &Value) -> TextResult {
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
    let mut decoder = Decode::new(models)?;
    decoder.push(&pcm);
    decoder.finish()
}

impl Provider {
    fn new(dir: &Path, vad_dir: &Path) -> Self {
        let begin = Instant::now();
        let mut state = State::default();
        match load(dir, vad_dir) {
            Ok(models) => {
                let (worker, work) = std_mpsc::sync_channel(1);
                match std::thread::Builder::new()
                    .name("tinyasr-decode".into())
                    .spawn(move || {
                        while let Ok(job) = work.recv() {
                            match job {
                                Job::Stream(input, cancelled) => {
                                    stream_job(&models, input, &cancelled)
                                }
                                Job::Wav(params, reply) => {
                                    let _ = reply.send(batch_job(&models, &params));
                                }
                            }
                        }
                    }) {
                    Ok(_) => {
                        eprintln!(
                            "{}",
                            json!({"event":"stt_ready","model":MODEL,"language":"ru","threads":2,"load_ms":begin.elapsed().as_millis()})
                        );
                        state.worker = Some(worker);
                    }
                    Err(_) => state.load_error = Some("worker_start_failed".into()),
                }
            }
            Err(error) => {
                eprintln!("{}", json!({"event":"stt_unavailable","reason":error}));
                state.load_error = Some(error);
            }
        }
        Self(Mutex::new(state))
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
        state.active.take();
        let (send, input) = mpsc::channel(PCM_QUEUE);
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker = state
            .worker
            .as_ref()
            .ok_or_else(|| state.load_error.clone().unwrap_or_else(|| "stopped".into()))?;
        worker
            .try_send(Job::Stream(input, cancelled.clone()))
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
            let worker = state
                .worker
                .as_ref()
                .ok_or_else(|| state.load_error.clone().unwrap_or_else(|| "stopped".into()))?;
            worker
                .try_send(Job::Wav(params, reply))
                .map_err(|_| "decoder_busy")?;
            state.batch = true;
        }
        let result = result.await;
        self.0.lock().unwrap().batch = false;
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
                "uninstall" => Ok(Value::Null),
                _ => Err("unsupported_method".into()),
            }
        })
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
    process::serve_rpc(move |_, _| Ok(Box::new(Provider::new(&dir, &vad)))).await
}
