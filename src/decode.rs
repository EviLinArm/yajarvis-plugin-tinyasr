//! PCM stream and WAV decoding on the dedicated model thread.
use crate::{
    Input, PCM_BLOCK, StreamProgress, TextResult,
    config::{Tuning, VAD_STEP_MS, WavDecoder},
    wav,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use jarvis_plugin_sdk::{Value, json, streaming_stt as stt};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
use tinyasr::{Event, Models, Online, Transcription, Word};
use tokio::sync::mpsc;

pub(super) fn self_test(models: &Models) -> bool {
    Decode::new(models, Tuning::default(), "ru")
        .and_then(|mut decoder| {
            decoder.push(&[0; PCM_BLOCK], 1.0)?;
            decoder.finish("self_test")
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

pub(super) fn stream_job(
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

pub(super) fn batch_job(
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
                check()?;
                for bytes in chunk.chunks(PCM_BLOCK * 2) {
                    for (sample, source) in floats.iter_mut().zip(wav::samples(bytes)) {
                        *sample = f32::from(source) * scale;
                    }
                    decoder.push(&floats[..bytes.len() / 2]);
                }
                consume(&mut decoder)?;
            }
            check()?;
            decoder.finish();
            consume(&mut decoder)?;
            decode_log("wav_context", samples, start.elapsed(), tuning);
            Ok(text)
        }
    }
}
