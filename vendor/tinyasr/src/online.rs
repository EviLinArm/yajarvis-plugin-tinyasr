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
    turn_pause: Option<usize>,
    digit_padding: usize,
}

// Allow an isolated word (possibly an address) extra time for the command
// to start. No keyword list or reference transcript is used.
const QUIET: usize = 24; // 768 ms
const ISOLATED_EXTRA: usize = 6; // 192 ms
const LOOKAHEAD: usize = 10 * CHUNK; // 320 ms of 16 kHz audio
const MAX_PADDING: usize = 5 * LOOKAHEAD; // cap synthetic silence at 1.6 s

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
            turn_pause: None,
            digit_padding: 0,
        })
    }

    /// Classic owns the utterance boundary. Keep all pieces until its End,
    /// including pieces arriving after the VAD falls silent.
    pub fn for_utterance(model: &'m Models, language: &str, pause: usize) -> Result<Self, String> {
        let mut online = Self::with_pause(model, language, usize::MAX)?;
        online.set_emit_partial(false);
        online.turn_pause = Some(pause);
        Ok(online)
    }

    // Stretch a sustained pause after a lone digit in the private decoder
    // only. Spread the look-ahead over multiple feeds. Never skip input,
    // advance VAD, or tell Classic that artificial samples were received.
    fn extend_digit_pause(&mut self) {
        let Some(pause) = self.turn_pause else { return };
        let start = pause.saturating_sub(8).max(16);
        if self.quiet < start || !(self.quiet - start).is_multiple_of(4) || self.digit_padding >= 3
        {
            return;
        }
        if self.digit_padding == 0 {
            let digit = self
                .tokens
                .last()
                .and_then(|t| self.model.asr.pieces.get(t.id as usize))
                .is_some_and(|s| s.ends_with(|c: char| c.is_ascii_digit()));
            if !digit || !Self::single_digit(&self.output()) {
                return;
            }
        }
        self.tokens.extend(self.stream.accept(&[0.0; LOOKAHEAD]));
        self.digit_padding += 1;
    }

    fn single_digit(words: &[Word]) -> bool {
        words
            .last()
            .is_some_and(|w| w.text.len() == 1 && w.text.as_bytes()[0].is_ascii_digit())
    }

    /// Has the detector seen speech in this utterance?
    pub fn heard_speech(&self) -> bool {
        self.spoke
    }

    /// A weak lexical piece can justify a separate context pass.
    pub fn uncertain(&self) -> bool {
        self.tokens.iter().any(|t| {
            t.logp < -0.5
                && self
                    .model
                    .asr
                    .pieces
                    .get(t.id as usize)
                    .is_some_and(|s| s.chars().any(char::is_alphanumeric))
        })
    }

    /// Finish a single Classic utterance. Count real trailing silence towards
    /// the look-ahead instead of appending a full second to every request.
    pub fn finish_utterance(&mut self, complete: impl FnOnce(&str) -> bool) -> Vec<Word> {
        if self.finished || !self.spoke {
            self.finished = true;
            return Vec::new();
        }
        self.finished = true;
        let model = self.model;
        model.with_threads(|| {
            self.tokens.extend(self.stream.accept(&self.pending));
            let words = self.output();
            // Only skip *synthetic* work. Require two full steps of real VAD
            // silence and check the final partial frame that VAD never saw.
            let settled =
                self.quiet * CHUNK >= 2 * LOOKAHEAD && self.pending.iter().all(|s| s.abs() < 0.01);
            self.pending.clear();
            if settled
                && let [word] = words.as_slice()
                && complete(&word.text)
                && !self.uncertain()
            {
                return words;
            }
            // A single digit can still grow into a multi-digit number.
            let number = Self::single_digit(&words);
            // Reserve at least 864 ms for delayed pieces. Bound the work even
            // if a host is configured with a very long endpoint timeout.
            let target = self.turn_pause.unwrap_or(QUIET).clamp(27, 32)
                + if words.len() < 2 { ISOLATED_EXTRA } else { 0 };
            let before = self.tokens.len();
            let extra = self.digit_padding * LOOKAHEAD;
            // A fraction of a step can produce zero encoder output. Complete
            // whole steps instead. Never count speculative padding twice.
            let missing = target.saturating_sub(self.quiet) * CHUNK;
            let minimum = missing.next_multiple_of(LOOKAHEAD).min(3 * LOOKAHEAD);
            let limit = if number {
                (minimum + 3 * LOOKAHEAD).min(MAX_PADDING)
            } else {
                minimum
            };
            for offset in (extra..limit).step_by(LOOKAHEAD) {
                let new = self.stream.accept(&[0.0; LOOKAHEAD]);
                // Keep the normal word-ending budget. Only shorten the extra
                // digit look-ahead when the original word has grown and a
                // whole subsequent step produced no token (15 can become 150).
                if number
                    && offset + LOOKAHEAD >= minimum
                    && offset + LOOKAHEAD < limit
                    && new.is_empty()
                    && self.tokens.len() > before
                {
                    let current = self.output();
                    if current.len() == words.len()
                        && current.last().is_some_and(|word| {
                            word.text.len() >= 2 && word.text.bytes().all(|b| b.is_ascii_digit())
                        })
                    {
                        return current;
                    }
                }
                self.tokens.extend(new);
            }
            if self.tokens.len() == before {
                words
            } else {
                self.output()
            }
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
                    self.digit_padding = 0;
                    self.quiet = 0;
                } else if self.spoke {
                    self.quiet += 1;
                }
                let changed = !new.is_empty() || self.spoke != was_speaking;
                self.tokens.extend(new);
                self.extend_digit_pause();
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
