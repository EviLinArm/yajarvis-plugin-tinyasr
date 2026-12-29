//! Streaming PCM decoding on the dedicated model thread.
use crate::{
    Input, PCM_BLOCK, StreamProgress, TextResult,
    config::{Quality, Tuning, VAD_STEP_MS},
    speech,
};
use jarvis_plugin_sdk::{json, streaming_stt as stt};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
use tinyasr::{Models, Online, Transcription, Word};
use tokio::sync::mpsc;

pub(super) fn self_test(models: &Models) -> bool {
    Decode::new(models, Tuning::default(), "ru")
        .and_then(|mut decoder| {
            decoder.push(&[0; PCM_BLOCK], &AtomicBool::new(false))?;
            decoder.finish("self_test", &AtomicBool::new(false), 0)
        })
        .is_ok_and(|text| text.is_empty())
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

// The local worker owns one decoder per request. Never carry PCM or tokens
// into a successor, even when cancellation races the last model operation.
const RATE: usize = stt::RATE as usize;
const REVIEW_LIMIT: usize = 4 * RATE;

fn context<'m>(
    models: &'m Models,
    language: &str,
    tuning: &Tuning,
) -> Result<Transcription<'m>, String> {
    let mut decoder = Transcription::new(models, language, 2)?;
    if !tuning.dictionary.is_empty() {
        let hints: Vec<_> = tuning.dictionary.iter().map(String::as_str).collect();
        decoder.set_context_phrases(&hints, tinyasr::DEFAULT_CONTEXT_SCORE);
    }
    Ok(decoder)
}

fn drain(
    decoder: &mut Transcription<'_>,
    text: &mut String,
    cancelled: &AtomicBool,
) -> Result<(), String> {
    loop {
        if cancelled.load(Ordering::Acquire) {
            return Err("cancelled".into());
        }
        let Some(piece) = decoder.next() else {
            return Ok(());
        };
        append_words(text, piece)?;
    }
}

enum Pass<'m> {
    Online(Box<Online<'m>>),
    Context(Box<Transcription<'m>>),
}

struct Decode<'m> {
    pass: Pass<'m>,
    models: &'m Models,
    language: &'static str,
    text: String,
    time: Duration,
    samples: usize,
    tuning: Tuning,
    review: Option<Vec<f32>>,
    gain: speech::QuietGain,
}

impl<'m> Decode<'m> {
    fn new(models: &'m Models, tuning: Tuning, language: &'static str) -> Result<Self, String> {
        let pass = if tuning.quality == Quality::Accurate {
            Pass::Context(Box::new(context(models, language, &tuning)?))
        } else {
            Pass::Online(Box::new(Online::for_utterance(
                models,
                language,
                tuning.pause_ms / VAD_STEP_MS,
            )?))
        };
        Ok(Self {
            pass,
            models,
            language,
            review: (tuning.quality == Quality::Balanced).then(Vec::new),
            text: String::new(),
            time: Duration::ZERO,
            samples: 0,
            tuning,
            gain: speech::QuietGain::default(),
        })
    }

    fn push(&mut self, pcm: &[i16], cancelled: &AtomicBool) -> Result<(), String> {
        let start = Instant::now();
        let gain = if self.tuning.quiet_speech {
            self.gain.block(pcm)
        } else {
            1.0
        };
        if self.samples + pcm.len() > REVIEW_LIMIT {
            self.review = None;
        }
        convert_pcm(pcm, gain, |floats| {
            match &mut self.pass {
                Pass::Online(decoder) => {
                    decoder.push(floats);
                    if let Some(review) = &mut self.review {
                        review.extend_from_slice(floats);
                    }
                }
                Pass::Context(decoder) => {
                    decoder.push(floats);
                    if self.samples / RATE != (self.samples + floats.len()) / RATE {
                        drain(decoder, &mut self.text, cancelled)?;
                    }
                }
            }
            Ok(())
        })?;
        self.samples += pcm.len();
        self.time += start.elapsed();
        Ok(())
    }

    // Borrow the decoder until after the worker sends its reply. Dropping
    // the encoder's layer buffers must not delay Classic's final result.
    fn finish(&mut self, mode: &str, cancelled: &AtomicBool, session: u64) -> TextResult {
        let start = Instant::now();
        let mut refined = false;
        match &mut self.pass {
            Pass::Context(decoder) => {
                decoder.finish();
                drain(decoder, &mut self.text, cancelled)?;
            }
            Pass::Online(decoder) => {
                let words = decoder.finish_utterance(speech::is_isolated_stop);
                append_words(&mut self.text, words)?;
                if let Some(review) = self.review.take()
                    && decoder.heard_speech()
                    && (self.text.is_empty()
                        || decoder.uncertain()
                        || !self.tuning.dictionary.is_empty()
                        || self.text.contains(|c: char| c.is_ascii_digit()))
                    && !cancelled.load(Ordering::Acquire)
                {
                    let mut second = context(self.models, self.language, &self.tuning)?;
                    second.push(&review);
                    second.finish();
                    let mut result = String::new();
                    drain(&mut second, &mut result, cancelled)?;
                    if result.chars().any(char::is_alphanumeric) {
                        self.text = result;
                        refined = true;
                    }
                }
            }
        }
        self.time += start.elapsed();
        eprintln!(
            "{}",
            json!({"event":"stt_done","mode":mode,"samples":self.samples,
            "decode_us":self.time.as_micros(),"threads":self.tuning.threads,"vad_pause_ms":self.tuning.pause_ms,
            "session":session,"flush_us":start.elapsed().as_micros(),"refined":refined,
            "quality":self.tuning.quality.label()})
        );
        format_result(std::mem::take(&mut self.text), self.language, &self.tuning)
    }
}

fn format_result(text: String, language: &str, tuning: &Tuning) -> TextResult {
    let text = if tuning.normalize && language == "ru" {
        speech::normalize(&text)
    } else {
        text
    };
    if text.len() > stt::MAX_TEXT_BYTES {
        return Err("transcript_limit".into());
    }
    Ok(text)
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

pub(super) fn stream_job(
    models: &Models,
    mut input: mpsc::Receiver<Input>,
    progress: &StreamProgress,
    tuning: Tuning,
    language: &'static str,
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
                    failure = decoder.push(&pcm, &progress.cancelled).err();
                }
            }
            Input::End(reply) => {
                let finish_started = Instant::now();
                let result = failure.map_or_else(
                    || decoder.finish("stream", &progress.cancelled, progress.session),
                    Err,
                );
                if !progress.cancelled.load(Ordering::Acquire) {
                    let _ = reply.send(result.map(|text| (text, finish_started)));
                }
                return;
            }
        }
    }
}
