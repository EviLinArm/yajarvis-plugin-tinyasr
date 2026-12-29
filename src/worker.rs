//! Single-owner model lifecycle and blocking decoder jobs.
use crate::{
    Job, ModelState, State,
    config::{MODEL, Weights, load_verified},
    decode::{self, batch_job, stream_job},
    lock_state,
};
use jarvis_plugin_sdk::json;
use std::{
    io,
    path::PathBuf,
    sync::{Arc, Mutex, Weak, mpsc::Receiver},
    time::Instant,
};
use tinyasr::Models;

struct WorkerExit(Weak<Mutex<State>>);

impl Drop for WorkerExit {
    fn drop(&mut self) {
        if let Some(shared) = self.0.upgrade() {
            let mut state = lock_state(&shared);
            if state.worker.is_some() {
                state.shutdown(Some("worker_stopped"));
            }
        }
    }
}

pub(super) fn spawn(
    state: &Arc<Mutex<State>>,
    dirs: [PathBuf; 2],
    work: Receiver<Job>,
    before_load: impl FnOnce() + Send + 'static,
) -> io::Result<()> {
    let shared = Arc::downgrade(state);
    std::thread::Builder::new()
        .name("tinyasr-decode".into())
        .spawn(move || {
            let _exit = WorkerExit(shared.clone());
            let mut loaded = None;
            before_load();
            let _ = update_weights(&shared, &dirs, &mut loaded, LoadRequest::Startup);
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
                            lock_state(&state).batch = None;
                        }
                        let _ = reply.send(text);
                    }
                    Job::Reload(revision, reply) => {
                        let _ = reply.send(update_weights(
                            &shared,
                            &dirs,
                            &mut loaded,
                            LoadRequest::Apply(revision),
                        ));
                    }
                    Job::SelfTest(reply) => {
                        let result = loaded
                            .as_ref()
                            .is_some_and(|loaded| decode::self_test(&loaded.models));
                        if let Some(state) = shared.upgrade() {
                            lock_state(&state).batch = None;
                        }
                        let _ = reply.send(result);
                    }
                }
            }
        })
        .map(|_| ())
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

#[derive(Clone, Copy)]
enum LoadRequest {
    Startup,
    Apply(u64),
}

struct Previous {
    paths: [PathBuf; 2],
    weights: Weights,
}

impl Previous {
    fn capture(loaded: &Loaded) -> Self {
        Self {
            paths: loaded.paths.clone(),
            weights: loaded.weights.clone(),
        }
    }

    // Restore the exact pair, even when a higher-priority cache appeared meanwhile.
    fn verify(&self) -> Result<(), LoadError> {
        let [asr, vad] = &self.paths;
        self.weights
            .verify_pair(
                asr.parent().ok_or(LoadError::PreviousUnavailable)?,
                vad.parent().ok_or(LoadError::PreviousUnavailable)?,
            )
            .map_err(|_| LoadError::PreviousUnavailable)?;
        Ok(())
    }

    fn restore(self) -> Result<Loaded, LoadError> {
        self.verify()?;
        Loaded::new(self.paths, self.weights).map_err(|_| LoadError::PreviousUnavailable)
    }
}

#[derive(Debug)]
pub(super) enum LoadError {
    Stopped,
    SettingsChanged,
    PreviousUnavailable,
    Model(String),
}

impl LoadError {
    pub(super) fn code(&self) -> &str {
        match self {
            Self::Stopped => "stopped",
            Self::SettingsChanged => "settings_changed",
            Self::PreviousUnavailable => "previous_weights_unavailable",
            Self::Model(error) => error,
        }
    }
}

fn reload(
    loaded: &mut Option<Loaded>,
    dirs: &[PathBuf; 2],
    weights: Weights,
    previous: Option<&Previous>,
    verified: impl FnOnce() -> Result<(), LoadError>,
) -> Result<bool, LoadError> {
    let paths = weights
        .verify(&dirs[0], &dirs[1])
        .map_err(LoadError::Model)?;
    if loaded
        .as_ref()
        .is_some_and(|model| model.weights == weights && model.paths == paths)
    {
        return Ok(false);
    }
    if let Some(previous) = previous {
        previous.verify()?;
    }
    verified()?;
    // One recognizer at a time, including during rollback.
    loaded.take();
    *loaded = Some(Loaded::new(paths, weights).map_err(LoadError::Model)?);
    Ok(true)
}

fn update_weights(
    shared: &Weak<Mutex<State>>,
    dirs: &[PathBuf; 2],
    loaded: &mut Option<Loaded>,
    request: LoadRequest,
) -> Result<bool, LoadError> {
    let begin = Instant::now();
    let initial = matches!(request, LoadRequest::Startup);
    loop {
        let shared = shared.upgrade().ok_or(LoadError::Stopped)?;
        let (weights, revision) = {
            let mut state = lock_state(&shared);
            if state.worker.is_none() {
                return Err(LoadError::Stopped);
            }
            state.model_state = ModelState::Checking;
            (state.config.weights.clone(), state.weights_revision)
        };
        let mut warning = false;
        let previous = loaded.as_ref().map(Previous::capture);
        let mut result = if matches!(request, LoadRequest::Apply(id) if id != revision) {
            Err(LoadError::SettingsChanged)
        } else {
            warning = crate::storage::reconcile(&dirs[0], &weights).is_err();
            reload(loaded, dirs, weights.clone(), previous.as_ref(), || {
                let mut state = lock_state(&shared);
                if state.worker.is_none() {
                    return Err(LoadError::Stopped);
                }
                if state.weights_revision != revision {
                    return Err(LoadError::SettingsChanged);
                }
                state.model_state = if initial {
                    ModelState::Loading
                } else {
                    ModelState::Applying
                };
                Ok(())
            })
        };
        if initial && matches!(result, Err(LoadError::Model(_))) && weights != Weights::default() {
            let _ = reload(loaded, dirs, Weights::default(), None, || {
                let state = lock_state(&shared);
                if state.worker.is_none() {
                    return Err(LoadError::Stopped);
                }
                if state.weights_revision != revision {
                    return Err(LoadError::SettingsChanged);
                }
                Ok(())
            });
        }
        if let Some(model) = loaded.as_ref() {
            warning |= crate::storage::record(&dirs[0], &model.paths).is_err();
        }
        let mut state = lock_state(&shared);
        state.storage_warning = warning;
        if state.worker.is_none() {
            return Err(LoadError::Stopped);
        }
        if revision != state.weights_revision {
            drop(state);
            if initial {
                loaded.take();
                continue;
            }
            if matches!(result, Ok(true)) {
                loaded.take();
            }
            result = Err(LoadError::SettingsChanged);
            state = lock_state(&shared);
        }
        if loaded.is_none()
            && let Some(previous) = previous
        {
            drop(state);
            match previous.restore() {
                Ok(old) => *loaded = Some(old),
                Err(error) => result = Err(error),
            }
            state = lock_state(&shared);
        }
        if state.worker.is_none() {
            return Err(LoadError::Stopped);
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
        state.load_error = result.as_ref().err().map(|e| e.code().to_owned());
        state.model_state = if loaded.is_some() {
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
        let threads = state.config.tuning.threads;
        state.model_loaded.notify_waiters();
        drop(state);
        if loaded.is_some() {
            eprintln!(
                "{}",
                json!({"event":"stt_ready","model":MODEL,
                "threads":threads,"load_ms":begin.elapsed().as_millis()})
            );
        } else {
            let reason = result
                .as_ref()
                .err()
                .and_then(|error| error.code().split([':', ';']).next())
                .unwrap_or("unknown");
            eprintln!("{}", json!({"event":"stt_unavailable","reason":reason}));
        }
        return result;
    }
}
