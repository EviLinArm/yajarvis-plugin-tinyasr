//! Local TinyASR-Lite1 extension, 2026-12-28. Greedy streaming for short commands.
//! Each request owns one encoder, decoder and Silero state. No second pass.
use crate::model::{Stream, Token};
use crate::text::{cap, spans, words};
use crate::vad::{CHUNK, VadState};
use crate::{Event, Models, Word};
use alloc::string::String;
use alloc::vec::Vec;

pub struct Online<'m> {
    model: &'m Models,
    stream: Stream<'m>,
    tokens: Vec<Token>,
    vad: VadState,
    pending: Vec<f32>,
    active: bool,
    spoke: bool,
    quiet: usize,
    pause: usize,
    processed: usize,
    endpoints: Vec<usize>,
    finished: bool,
    emit_partial: bool,
}

// Allow an isolated word (possibly an address) extra time for the command
// to start. No keyword list or reference transcript is used.
const QUIET: usize = 24; // 768 ms
const ISOLATED_EXTRA: usize = 6; // 192 ms

impl<'m> Online<'m> {
    pub fn new(model: &'m Models, language: &str) -> Result<Self, String> {
        Self::with_pause(model, language, QUIET)
    }

    /// Configure the number of 512-sample VAD frames before a commit.
    pub fn with_pause(model: &'m Models, language: &str, pause: usize) -> Result<Self, String> {
        Ok(Self {
            model,
            stream: model.asr.stream(model.one_lang(language)?),
            tokens: Vec::new(),
            vad: VadState::new(),
            pending: Vec::with_capacity(CHUNK),
            active: false,
            spoke: false,
            quiet: 0,
            pause,
            processed: 0,
            endpoints: Vec::new(),
            finished: false,
            emit_partial: true,
        })
    }

    /// Disable partial text construction for callers that consume only commits.
    pub fn set_emit_partial(&mut self, enabled: bool) {
        self.emit_partial = enabled;
    }

    /// Source sample positions of VAD commits. EOF never counts as a VAD commit.
    pub fn endpoints(&self) -> &[usize] {
        &self.endpoints
    }

    fn output(&self) -> Vec<Word> {
        let raw = words(&self.model.asr.pieces, &self.tokens, 0.0);
        let times = spans(&raw, 0.0, |_| None);
        raw.into_iter()
            .zip(times)
            .enumerate()
            .map(|(i, (w, (start, end)))| Word {
                text: if i == 0 { cap(&w.w) } else { w.w },
                start,
                end,
                join: w.join,
            })
            .collect()
    }

    fn commit(&mut self, events: &mut Vec<Event>) {
        let out = self.output();
        if !out.is_empty() {
            events.push(Event::Commit(out));
        }
        self.tokens.clear();
        self.spoke = false;
        self.quiet = 0;
    }

    pub fn push(&mut self, mut samples: &[f32]) -> Vec<Event> {
        let mut events = Vec::new();
        if self.finished {
            return events;
        }
        let model = self.model;
        model.with_threads(|| {
            while !samples.is_empty() {
                let n = samples.len().min(CHUNK - self.pending.len());
                self.pending.extend_from_slice(&samples[..n]);
                samples = &samples[n..];
                if self.pending.len() < CHUNK {
                    break;
                }
                // Always feed the encoder, including audio preceding the VAD onset.
                let new = self.stream.accept(&self.pending);
                let p = model.vad.chunk(&mut self.vad, &self.pending);
                self.processed += CHUNK;
                self.pending.clear();
                self.active = p > model.asr.vad_on || (self.active && p > model.asr.vad_off);
                let was_speaking = self.spoke;
                if self.active {
                    self.spoke = true;
                    self.quiet = 0;
                } else if self.spoke {
                    self.quiet += 1;
                }
                let changed = !new.is_empty() || self.spoke != was_speaking;
                self.tokens.extend(new);
                if self.quiet >= self.pause.saturating_add(ISOLATED_EXTRA)
                    || (self.quiet >= self.pause
                        && words(&model.asr.pieces, &self.tokens, 0.0)
                            .iter()
                            .filter(|word| word.w.chars().any(char::is_alphanumeric))
                            .nth(1)
                            .is_some())
                {
                    self.endpoints.push(self.processed);
                    self.commit(&mut events);
                } else if self.emit_partial && self.spoke && changed {
                    events.push(Event::Partial {
                        open: Vec::new(),
                        tail: self.output(),
                    });
                }
            }
        });
        events
    }

    /// Flush a truncated request only. Natural endpoints already consumed real silence.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        if self.finished {
            return events;
        }
        self.finished = true;
        let model = self.model;
        model.with_threads(|| {
            if !self.pending.is_empty() {
                self.tokens.extend(self.stream.accept(&self.pending));
                self.pending.clear();
            }
            if self.spoke {
                self.tokens.extend(self.stream.finish());
                self.commit(&mut events);
            }
        });
        events
    }
}
