use jarvis_plugin_sdk::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use tinyasr::Models;

const ASR_FILE: &str = "en-ru-uk.tzf";
const ASR_SHA256: &str = "78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69";
const VAD_FILE: &str = "silero_vad.onnx";
const VAD_SHA256: &str = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31";
pub const VAD_STEP_MS: usize = 32;

#[derive(Clone, Copy)]
pub struct Tuning {
    pub threads: usize,
    pub pause_ms: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            threads: 2,
            pause_ms: 768,
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
struct Asset {
    name: String,
    sha256: String,
}

#[derive(Clone, PartialEq, Eq)]
pub struct Weights {
    asr: Asset,
    vad: Asset,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            asr: Asset {
                name: ASR_FILE.into(),
                sha256: ASR_SHA256.into(),
            },
            vad: Asset {
                name: VAD_FILE.into(),
                sha256: VAD_SHA256.into(),
            },
        }
    }
}

#[derive(Default)]
pub struct Config {
    pub tuning: Tuning,
    pub weights: Weights,
}

impl Config {
    pub fn read(settings: &Map<String, Value>) -> Result<Self, String> {
        let defaults = Self::default();
        let pause_ms = number(
            settings,
            "vad_pause_ms",
            defaults.tuning.pause_ms,
            320,
            1600,
        )?;
        if !pause_ms.is_multiple_of(VAD_STEP_MS) {
            return Err("Пауза распознавания должна быть кратна 32 мс.".into());
        }
        Ok(Self {
            tuning: Tuning {
                threads: number(settings, "threads", defaults.tuning.threads, 1, 4)?,
                pause_ms,
            },
            weights: Weights {
                asr: asset(
                    settings,
                    "asr_file",
                    "asr_sha256",
                    ".tzf",
                    defaults.weights.asr,
                )?,
                vad: asset(
                    settings,
                    "vad_file",
                    "vad_sha256",
                    ".onnx",
                    defaults.weights.vad,
                )?,
            },
        })
    }
}

impl Weights {
    pub fn names(&self) -> (&str, &str) {
        (&self.asr.name, &self.vad.name)
    }

    pub fn verify(&self, dir: &Path, vad_dir: &Path) -> Result<[PathBuf; 2], String> {
        Ok([
            self.asr.verify(dir, ASR_FILE, ASR_SHA256, 48 << 20)?,
            self.vad.verify(vad_dir, VAD_FILE, VAD_SHA256, 4 << 20)?,
        ])
    }
}

impl Asset {
    fn verify(
        &self,
        dir: &Path,
        default_name: &str,
        default_sha: &str,
        limit: u64,
    ) -> Result<PathBuf, String> {
        let path = dir.join(&self.name);
        let meta = path
            .symlink_metadata()
            .map_err(|_| format!("missing_weights: {}", self.name))?;
        // The existing installation may link the pinned weights from a separate disk.
        if !meta.is_file()
            && !(meta.is_symlink() && self.name == default_name && self.sha256 == default_sha)
        {
            return Err(format!("invalid_weight_file: {}", self.name));
        }
        if !path
            .metadata()
            .is_ok_and(|meta| meta.is_file() && meta.len() <= limit)
        {
            return Err(format!("invalid_weight_size_or_type: {}", self.name));
        }
        let file = File::open(&path).map_err(|_| format!("unreadable_weights: {}", self.name))?;
        let mut sha = Sha256::new();
        let size = io::copy(&mut file.take(limit + 1), &mut sha)
            .map_err(|_| format!("unreadable_weights: {}", self.name))?;
        if size > limit || format!("{:x}", sha.finalize()) != self.sha256 {
            return Err(format!("bad_weight_hash: {}", self.name));
        }
        Ok(path)
    }
}

pub fn load_verified([asr, vad]: [PathBuf; 2]) -> Result<Models, String> {
    let models =
        Models::load_file(asr, vad).map_err(|error| format!("model_load_failed: {error}"))?;
    if !models.langs().contains(&"ru") {
        return Err("model_missing_russian".into());
    }
    Ok(models)
}

fn number(
    settings: &Map<String, Value>,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    match settings.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|&n| n.fract() == 0.0 && n >= min as f64 && n <= max as f64)
            .map(|n| n as usize)
            .ok_or_else(|| format!("{key} принимает целое число от {min} до {max}.")),
    }
}

fn text<'a>(settings: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, String> {
    match settings.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(|s| Some(s.trim()).filter(|s| !s.is_empty()))
            .ok_or_else(|| format!("{key} должен быть строкой.")),
    }
}

fn asset(
    settings: &Map<String, Value>,
    name_key: &str,
    sha_key: &str,
    suffix: &str,
    default: Asset,
) -> Result<Asset, String> {
    let name = text(settings, name_key)?.unwrap_or(&default.name);
    if name.len() > 64
        || !name.ends_with(suffix)
        || !name
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric)
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return Err(format!(
            "Укажите имя файла {suffix} без каталога. Допустимы латиница, цифры, точка, дефис и подчёркивание."
        ));
    }
    let sha256 = match text(settings, sha_key)? {
        Some(sha) if sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) => {
            sha.to_ascii_lowercase()
        }
        None if name == default.name => default.sha256,
        _ => {
            return Err(format!(
                "Для {name} нужен SHA-256 из 64 шестнадцатеричных символов."
            ));
        }
    };
    Ok(Asset {
        name: name.into(),
        sha256,
    })
}
