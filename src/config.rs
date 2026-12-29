use jarvis_plugin_sdk::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use serde::Deserialize;
use tinyasr::Models;

pub const MODEL: &str = "en-ru-uk";
pub const VAD_STEP_MS: usize = 32;

#[derive(Deserialize)]
struct Manifest {
    revision: String,
    assets: Vec<PinnedAsset>,
}

#[derive(Deserialize)]
pub(crate) struct PinnedAsset {
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    pub url: String,
    pub gzip_bytes: u64,
    pub gzip_sha256: String,
}

fn manifest() -> &'static Manifest {
    static MANIFEST: OnceLock<Manifest> = OnceLock::new();
    MANIFEST.get_or_init(|| {
        serde_json::from_str(include_str!("../model-manifest.json"))
            .expect("bundled model manifest")
    })
}

fn pinned(name: &str) -> &'static PinnedAsset {
    manifest()
        .assets
        .iter()
        .find(|asset| asset.file == name)
        .expect("bundled model asset")
}

pub(crate) fn revision() -> &'static str {
    &manifest().revision
}

pub(crate) fn standard_assets() -> &'static [PinnedAsset] {
    &manifest().assets
}

pub(crate) fn downloaded_dir(root: &Path) -> PathBuf {
    root.join(format!("tinyasr-v2-{}", manifest().revision))
}

fn temporary_root() -> Result<&'static Path, String> {
    let tmpfs = std::fs::read_to_string("/proc/mounts").is_ok_and(|mounts| {
        mounts.lines().any(|line| {
            let mut fields = line.split_ascii_whitespace();
            fields.next();
            fields.next() == Some("/tmp") && fields.next() == Some("tmpfs")
        })
    });
    if !tmpfs {
        return Err("temporary_requires_tmpfs".into());
    }
    Ok(Path::new("/tmp"))
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Mode {
    #[default]
    Auto,
    Wav,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Language {
    #[default]
    Russian,
    Ukrainian,
    English,
    Profile,
}

impl Language {
    pub fn resolve(self, profile: &str) -> Result<&'static str, String> {
        match self {
            Self::Russian => Ok("ru"),
            Self::Ukrainian => Ok("uk"),
            Self::English => Ok("en"),
            Self::Profile => {
                let normalized = profile.trim().to_ascii_lowercase().replace('_', "-");
                let mut parts = normalized.split('-');
                let language = parts.next().unwrap_or_default();
                if parts.any(|part| {
                    part.is_empty()
                        || part.len() > 8
                        || !part.bytes().all(|ch| ch.is_ascii_alphanumeric())
                }) {
                    return Err("unsupported_language".into());
                }
                match language {
                    "" if normalized.is_empty() => Ok("ru"),
                    "ru" => Ok("ru"),
                    "uk" => Ok("uk"),
                    "en" => Ok("en"),
                    _ => Err("unsupported_language".into()),
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WavDecoder {
    #[default]
    Online,
    Context,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum Storage {
    #[default]
    Auto,
    Data,
    Temporary,
    Custom,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Quality {
    #[default]
    Fast,
    Balanced,
    Accurate,
}

impl Quality {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fast => "Быстрый",
            Self::Balanced => "Сбалансированный",
            Self::Accurate => "Точный",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tuning {
    pub quality: Quality,
    pub dictionary: Arc<[String]>,
    pub normalize: bool,
    pub quiet_speech: bool,
    pub threads: usize,
    pub pause_ms: usize,
    pub mode: Mode,
    pub language: Language,
    pub wav_decoder: WavDecoder,
    pub beam: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            quality: Quality::Fast,
            dictionary: Arc::default(),
            normalize: false,
            quiet_speech: false,
            threads: 2,
            pause_ms: 768,
            mode: Mode::Auto,
            language: Language::Russian,
            wav_decoder: WavDecoder::Online,
            beam: 1,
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
    storage: Storage,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            asr: Asset::from(pinned("en-ru-uk.tzf")),
            vad: Asset::from(pinned("silero_vad.onnx")),
            storage: Storage::Auto,
        }
    }
}

impl From<&PinnedAsset> for Asset {
    fn from(pinned: &PinnedAsset) -> Self {
        Self {
            name: pinned.file.clone(),
            sha256: pinned.sha256.clone(),
        }
    }
}

#[derive(Clone, Default, Eq, PartialEq)]
pub struct Config {
    pub tuning: Tuning,
    pub weights: Weights,
    pub vpn_only: bool,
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
        let quality = match text(settings, "quality")?.unwrap_or("fast") {
            "fast" => Quality::Fast,
            "balanced" => Quality::Balanced,
            "accurate" => Quality::Accurate,
            _ => return Err("Выберите профиль распознавания.".into()),
        };
        let dictionary = parse_dictionary(text(settings, "dictionary")?.unwrap_or_default())?;
        let mode = match text(settings, "mode")?.unwrap_or("auto") {
            "auto" => Mode::Auto,
            "wav" => Mode::Wav,
            _ => return Err("Выберите режим Auto или WAV.".into()),
        };
        let language = match text(settings, "language")?.unwrap_or("ru") {
            "ru" => Language::Russian,
            "uk" => Language::Ukrainian,
            "en" => Language::English,
            "profile" => Language::Profile,
            _ => return Err("Выберите русский, украинский, английский или язык профиля.".into()),
        };
        let wav_decoder = match text(settings, "wav_decoder")?.unwrap_or("online") {
            "online" => WavDecoder::Online,
            "context" => WavDecoder::Context,
            _ => return Err("Выберите декодер WAV Online или Context.".into()),
        };
        let beam = match settings.get("wav_beam") {
            Some(Value::String(value)) => value.parse().unwrap_or_default(),
            _ => number(settings, "wav_beam", 1, 1, 4)?,
        };
        if !matches!(beam, 1 | 2 | 4) {
            return Err("Для WAV Context выберите Beam 1, 2 или 4.".into());
        }
        let storage = match text(settings, "storage")?.unwrap_or("auto") {
            "auto" => Storage::Auto,
            "data" => Storage::Data,
            "temporary" => Storage::Temporary,
            "custom" => Storage::Custom,
            _ => return Err("Выберите место хранения весов.".into()),
        };
        let weights = Weights {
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
            storage,
        };
        if storage == Storage::Temporary && !weights.standard() {
            return Err("Временный каталог поддерживает только стандартные веса.".into());
        }
        let vpn_only = match settings.get("vpn_only") {
            None | Some(Value::Null) => false,
            Some(value) => value
                .as_bool()
                .ok_or("Настройка загрузки через VPN должна быть переключателем.")?,
        };
        Ok(Self {
            tuning: Tuning {
                quality,
                dictionary,
                normalize: flag(settings, "normalize_units")?,
                quiet_speech: flag(settings, "quiet_speech")?,
                threads: number(settings, "threads", defaults.tuning.threads, 1, 4)?,
                pause_ms,
                mode,
                language,
                wav_decoder,
                beam,
            },
            weights,
            vpn_only,
        })
    }
}

impl Weights {
    pub fn names(&self) -> (&str, &str) {
        (&self.asr.name, &self.vad.name)
    }

    pub(crate) fn temporary(&self) -> bool {
        self.storage == Storage::Temporary
    }

    fn standard(&self) -> bool {
        self.asr == Asset::from(pinned("en-ru-uk.tzf"))
            && self.vad == Asset::from(pinned("silero_vad.onnx"))
    }

    pub fn source(&self, path: &Path) -> &'static str {
        if self.storage == Storage::Temporary {
            "временный каталог"
        } else if !self.standard() || self.storage == Storage::Custom {
            "собственные файлы"
        } else if path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .is_some_and(|n| n == crate::storage::MODELS)
        {
            "data/models.tmp"
        } else if path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::file_name)
            .is_some_and(|n| n == "models")
        {
            "прежнее внешнее хранилище"
        } else if path.parent().and_then(Path::file_name)
            == downloaded_dir(Path::new(".")).file_name()
        {
            "загрузка в панели"
        } else if path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == format!("tinyasr-{}", manifest().revision).as_str())
        {
            "версия из установщика"
        } else {
            "каталог данных плагина"
        }
    }

    pub(crate) fn check_download(&self) -> Result<(), String> {
        if !self.standard() || self.storage == Storage::Custom {
            return Err(
                "Выбраны собственные веса. Установите их вручную или выберите стандартные файлы."
                    .into(),
            );
        }
        Ok(())
    }

    pub(crate) fn download_root<'a>(&self, dir: &'a Path) -> Result<(&'a Path, bool), String> {
        self.check_download()?;
        if self.storage == Storage::Temporary {
            return Ok((temporary_root()?, true));
        }
        Ok((dir, false))
    }

    pub(crate) fn verify_pair(
        &self,
        asr_dir: &Path,
        vad_dir: &Path,
    ) -> Result<[PathBuf; 2], String> {
        Ok([
            self.asr.verify(asr_dir, pinned("en-ru-uk.tzf"), 48 << 20)?,
            self.vad
                .verify(vad_dir, pinned("silero_vad.onnx"), 4 << 20)?,
        ])
    }

    pub fn verify(&self, dir: &Path, vad_dir: &Path) -> Result<[PathBuf; 2], String> {
        let check = |asr_dir: &Path, vad_dir: &Path| self.verify_pair(asr_dir, vad_dir);
        let name = format!("tinyasr-{}", manifest().revision);
        if self.storage == Storage::Temporary {
            let root = temporary_root()?;
            let temp = root.join(name);
            return check(&temp, &temp).or_else(|error| {
                let downloaded = downloaded_dir(root);
                if downloaded
                    .symlink_metadata()
                    .is_ok_and(|meta| meta.is_dir())
                {
                    check(&downloaded, &downloaded)
                } else {
                    Err(error)
                }
            });
        }
        if self.standard() && self.storage != Storage::Custom {
            // Preserve offline access if moving to models.tmp is blocked.
            let mut failure = None;
            for root in [
                crate::storage::models(dir),
                crate::storage::previous_root(dir),
            ]
            .into_iter()
            .flatten()
            {
                if let Some(pair) = crate::storage::published(&root) {
                    match check(&pair, &pair) {
                        Ok(paths) => return Ok(paths),
                        Err(e) => failure = Some(e),
                    }
                }
            }
            if let Some(error) = failure
                && !dir.join(&self.asr.name).is_file()
                && !dir.join(&name).is_dir()
                && !downloaded_dir(dir).is_dir()
            {
                return Err(error);
            }
        }
        let local = check(dir, vad_dir);
        if local.is_ok() || !self.standard() || self.storage == Storage::Custom {
            return local;
        }
        let installed = dir.join(name);
        let legacy = if installed.is_dir() {
            check(&installed, &installed)
        } else {
            local
        };
        if legacy.is_ok() {
            return legacy;
        }
        let downloaded = downloaded_dir(dir);
        if downloaded
            .symlink_metadata()
            .is_ok_and(|meta| meta.is_dir())
        {
            return check(&downloaded, &downloaded);
        }
        legacy
    }
}

impl Asset {
    fn verify(&self, dir: &Path, pinned: &PinnedAsset, limit: u64) -> Result<PathBuf, String> {
        let path = dir.join(&self.name);
        let standard = self.name == pinned.file && self.sha256 == pinned.sha256;
        let meta = path
            .symlink_metadata()
            .map_err(|_| format!("missing_weights: {}", self.name))?;
        // Older installs may link the pinned weights from a separate disk.
        if !(meta.is_file() || meta.is_symlink() && standard) {
            return Err(format!("invalid_weight_file: {}", self.name));
        }
        if !path.metadata().is_ok_and(|meta| {
            meta.is_file() && meta.len() <= limit && (!standard || meta.len() == pinned.bytes)
        }) {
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
    let models = Models::load_file(asr, vad).map_err(|_| "model_load_failed")?;
    if !models.langs().contains(&"ru") {
        return Err("model_missing_russian".into());
    }
    Ok(models)
}

fn flag(settings: &Map<String, Value>, key: &str) -> Result<bool, String> {
    match settings.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| format!("{key} должен быть переключателем.")),
    }
}

fn parse_dictionary(raw: &str) -> Result<Arc<[String]>, String> {
    if raw.len() > 2048 {
        return Err("Сократите словарь до 2048 байт.".into());
    }
    let mut phrases = Vec::new();
    for word in raw
        .split([',', ';', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if word.chars().count() > 64
            || !word.chars().any(char::is_alphanumeric)
            || word.chars().any(char::is_control)
        {
            return Err("В каждой подсказке нужна буква или цифра. Длина до 64 символов.".into());
        }
        let phrase = word.to_lowercase();
        if !phrases.contains(&phrase) {
            if phrases.len() >= 32 {
                return Err("В словаре можно указать до 32 подсказок.".into());
            }
            phrases.push(phrase);
        }
    }
    Ok(phrases.into())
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
