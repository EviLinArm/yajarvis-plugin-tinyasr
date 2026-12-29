use crate::config::{PinnedAsset, Weights, downloaded_dir, standard_assets};
use crate::storage;
use flate2::read::MultiGzDecoder;
use jarvis_plugin_sdk::{Value, process::HostLink};
use reqwest::{Client, Proxy, Response, Url, header, redirect};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Cursor, Read, Write},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;

const APP_RESERVE: u64 = 8 << 20;
const RAM_RESERVE: u64 = 128 << 20;
const OWNER_FILE: &str = ".owner";
const MAX_REDIRECTS: usize = 4;
const TRANSFER_CHUNK: usize = 32 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RouteKind {
    Direct,
    Vpn,
}

impl RouteKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Direct => "Напрямую",
            Self::Vpn => "Через VPN YaJarvis",
        }
    }
}

pub(crate) enum DownloadError {
    RouteUnavailable,
    VpnRequired,
    RouteChanged,
    Source,
    Transfer,
    InvalidWeights,
    Storage,
    Busy,
    Space { free: u64, required: u64 },
    Memory,
    CacheExists,
}

impl DownloadError {
    pub fn message(self) -> String {
        match self {
            Self::RouteUnavailable => {
                "Маршрут недоступен. Проверьте Сеть → VPN и разрешение плагина, затем повторите."
            }
            Self::VpnRequired => {
                "Маршрут недоступен. Включите VPN для TinyASR Classic в разделе Сеть → VPN."
            }
            Self::RouteChanged => {
                "Маршрут загрузки изменился. Проверьте Сеть → VPN и запустите загрузку снова."
            }
            Self::Source => {
                "Сервер предложил неподдерживаемый адрес загрузки. Используйте проверенные файлы или установщик на ПК."
            }
            Self::Transfer => {
                "Не удалось скачать веса. Проверьте подключение и маршрут, затем повторите."
            }
            Self::InvalidWeights => "Размер или SHA-256 весов не совпал. Повторите загрузку.",
            Self::Storage => {
                "Запись в каталог весов не удалась. Проверьте свободное место и доступность каталога."
            }
            Self::Busy => "Другая установка уже идёт. Дождитесь её завершения.",
            Self::Space { free, required } => {
                return format!("Свободно {free} байт. Нужно {required} байт с резервом 8 МиБ. Не хватает {} байт.", required - free);
            }
            Self::Memory => {
                "Недостаточно запаса памяти для загрузки во временный каталог. Выберите постоянное хранилище."
            }
            Self::CacheExists => {
                "В каталоге загрузок уже есть непроверенная копия. Используйте ручную установку или установщик на ПК."
            }
        }.into()
    }
}

type Result<T> = std::result::Result<T, DownloadError>;

pub(crate) enum Route {
    Direct,
    Vpn(Box<Proxy>),
}

impl Route {
    fn parse(value: Value, vpn_only: bool) -> Result<Self> {
        let fields = value.as_object().ok_or(DownloadError::RouteUnavailable)?;
        if fields.is_empty() {
            return if vpn_only {
                Err(DownloadError::VpnRequired)
            } else {
                Ok(Self::Direct)
            };
        }
        if fields
            .keys()
            .any(|field| !matches!(field.as_str(), "socks" | "user" | "pass" | "udp"))
            || fields.get("udp").is_some_and(|udp| !udp.is_boolean())
        {
            return Err(DownloadError::RouteUnavailable);
        }
        let endpoint = fields
            .get("socks")
            .and_then(Value::as_str)
            .and_then(|address| address.parse::<SocketAddr>().ok())
            .filter(|address| address.ip().is_loopback() && address.port() > 0)
            .ok_or(DownloadError::RouteUnavailable)?;
        let credential = |name| {
            fields
                .get(name)
                .and_then(Value::as_str)
                .filter(|s| (1..=255).contains(&s.len()))
                .ok_or(DownloadError::RouteUnavailable)
        };
        let proxy = Proxy::all(format!("socks5h://{endpoint}"))
            .map_err(|_| DownloadError::RouteUnavailable)?
            .basic_auth(credential("user")?, credential("pass")?);
        Ok(Self::Vpn(Box::new(proxy)))
    }

    pub(crate) async fn query(host: &HostLink, vpn_only: bool) -> Result<Self> {
        let reply = host
            .network()
            .await
            .map_err(|_| DownloadError::RouteUnavailable)?;
        Self::parse(reply, vpn_only)
    }

    pub(crate) fn kind(&self) -> RouteKind {
        match self {
            Self::Direct => RouteKind::Direct,
            Self::Vpn(_) => RouteKind::Vpn,
        }
    }

    fn client(self, expected: RouteKind) -> Result<Client> {
        if self.kind() != expected {
            return Err(DownloadError::RouteChanged);
        }
        let mut builder = Client::builder()
            .no_proxy()
            .https_only(true)
            .redirect(redirect::Policy::none())
            .connect_timeout(Duration::from_secs(8))
            .read_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(110));
        if let Self::Vpn(proxy) = self {
            builder = builder.proxy(*proxy);
        }
        builder.build().map_err(|_| DownloadError::RouteUnavailable)
    }
}

fn check_url(url: &Url) -> Result<()> {
    if url.scheme() != "https"
        || url.port_or_known_default() != Some(443)
        || !url.username().is_empty()
        || url.password().is_some()
        || !matches!(url.host_str(), Some("huggingface.co" | "us.aws.cdn.hf.co"))
    {
        return Err(DownloadError::Source);
    }
    Ok(())
}

async fn fetch(
    host: &HostLink,
    vpn_only: bool,
    expected: RouteKind,
    asset: &PinnedAsset,
) -> Result<Response> {
    let mut url = Url::parse(&asset.url).map_err(|_| DownloadError::Source)?;
    for _ in 0..=MAX_REDIRECTS {
        check_url(&url)?;
        // Resolve again before every HTTP request, including redirects and retries.
        let client = Route::query(host, vpn_only).await?.client(expected)?;
        let response = client
            .get(url.clone())
            .header(header::ACCEPT_ENCODING, "identity")
            .send()
            .await
            .map_err(|_| DownloadError::Transfer)?;
        if response.status().is_redirection() {
            let next = response
                .headers()
                .get(header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or(DownloadError::Source)?;
            url = url.join(next).map_err(|_| DownloadError::Source)?;
        } else if response.status() == reqwest::StatusCode::OK {
            return Ok(response);
        } else {
            return Err(DownloadError::Transfer);
        }
    }
    Err(DownloadError::Source)
}

fn check_budget(free: u64, remaining: u64) -> Result<()> {
    let required = remaining.saturating_add(APP_RESERVE);
    if free < required {
        return Err(DownloadError::Space { free, required });
    }
    Ok(())
}

fn check_space(root: &Path, remaining: u64) -> Result<()> {
    check_budget(
        fs2::available_space(root).map_err(|_| DownloadError::Storage)?,
        remaining,
    )
}

struct Staging {
    path: PathBuf,
    _lock: File,
}

fn remove_staging(path: &Path) {
    if !path.symlink_metadata().is_ok_and(|meta| meta.is_dir()) {
        return;
    }
    for asset in standard_assets() {
        let _ = fs::remove_file(path.join(&asset.file));
    }
    let _ = fs::remove_file(path.join(OWNER_FILE));
    let _ = fs::remove_dir(path);
}

pub(crate) fn clear_interrupted_staging(root: &Path, owner: &str) -> Result<()> {
    for entry in fs::read_dir(root)
        .map_err(|_| DownloadError::Storage)?
        .flatten()
    {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let download = name
            .strip_prefix(".tinyasr-v2-")
            .and_then(|s| s.split_once('-'))
            .is_some_and(|(pid, nonce)| {
                pid.parse::<u32>().is_ok() && nonce.parse::<u128>().is_ok()
            });
        // The PC installer and migration hold the same exclusive lock.
        let interrupted = owner == storage::owner()
            && (name
                .strip_prefix(".tinyasr-install.")
                .is_some_and(|s| s.len() == 8 && s.bytes().all(|b| b.is_ascii_alphanumeric()))
                || name.strip_prefix(".migrate-") == Some(crate::config::revision()));
        if !(download || interrupted) || !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let path = entry.path();
        let marker = path.join(OWNER_FILE);
        if !marker
            .symlink_metadata()
            .is_ok_and(|meta| meta.is_file() && meta.len() == owner.len() as u64)
            || !fs::read(marker).is_ok_and(|bytes| bytes == owner.as_bytes())
        {
            continue;
        }
        let owns_contents = fs::read_dir(&path).is_ok_and(|mut entries| {
            entries.all(|entry| {
                entry.is_ok_and(|entry| {
                    entry.file_type().is_ok_and(|kind| kind.is_file())
                        && entry.file_name().to_str().is_some_and(|name| {
                            name == OWNER_FILE
                                || standard_assets().iter().any(|asset| asset.file == name)
                        })
                })
            })
        });
        if owns_contents {
            remove_staging(&path);
        }
    }
    Ok(())
}

impl Staging {
    fn new(root: &Path, temporary: bool, lock: File, data_home: &Path) -> Result<Self> {
        let owner = if !temporary && storage::models(data_home).as_deref() == Some(root) {
            storage::owner()
        } else {
            let identity = data_home
                .canonicalize()
                .map_err(|_| DownloadError::Storage)?;
            format!(
                "tinyasr-classic/v2:{:x}",
                Sha256::digest(identity.as_os_str().as_encoded_bytes())
            )
        };
        clear_interrupted_staging(root, &owner)?;
        let peak: u64 = standard_assets().iter().map(|asset| asset.bytes).sum();
        check_space(root, peak)?;
        if temporary {
            let info = fs::read_to_string("/proc/meminfo").map_err(|_| DownloadError::Memory)?;
            let available = info.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")?
                    .split_ascii_whitespace()
                    .next()?
                    .parse::<u64>()
                    .ok()
            });
            let needed = peak + RAM_RESERVE + 4 * TRANSFER_CHUNK as u64;
            if !available.is_some_and(|kib| kib >= needed.div_ceil(1024)) {
                return Err(DownloadError::Memory);
            }
        }
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| DownloadError::Storage)?;
        let path = root.join(format!(
            ".tinyasr-v2-{}-{}",
            std::process::id(),
            nonce.as_nanos()
        ));
        fs::create_dir(&path).map_err(|_| DownloadError::Storage)?;
        let stage = Self { path, _lock: lock };
        fs::write(stage.path.join(OWNER_FILE), owner).map_err(|_| DownloadError::Storage)?;
        Ok(stage)
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        remove_staging(&self.path);
    }
}

async fn send_archive(
    mut response: Response,
    asset: &PinnedAsset,
    chunks: mpsc::Sender<Vec<u8>>,
) -> Result<()> {
    if response
        .content_length()
        .is_some_and(|size| size != asset.gzip_bytes)
    {
        return Err(DownloadError::InvalidWeights);
    }
    let mut digest = Sha256::new();
    let mut size = 0;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| DownloadError::Transfer)?
    {
        size += chunk.len() as u64;
        if size > asset.gzip_bytes {
            return Err(DownloadError::InvalidWeights);
        }
        digest.update(&chunk);
        for part in chunk.chunks(TRANSFER_CHUNK) {
            chunks
                .send(part.to_vec())
                .await
                .map_err(|_| DownloadError::InvalidWeights)?;
        }
    }
    if size != asset.gzip_bytes || format!("{:x}", digest.finalize()) != asset.gzip_sha256 {
        return Err(DownloadError::InvalidWeights);
    }
    Ok(())
}

struct ArchiveStream {
    pending: mpsc::Receiver<Vec<u8>>,
    current: Cursor<Vec<u8>>,
}

impl Read for ArchiveStream {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        if self.current.position() == self.current.get_ref().len() as u64 {
            let Some(chunk) = self.pending.blocking_recv() else {
                return Ok(0);
            };
            self.current = Cursor::new(chunk);
        }
        self.current.read(output)
    }
}

fn expand(stage: &Staging, asset: &PinnedAsset, pending: mpsc::Receiver<Vec<u8>>) -> Result<()> {
    let input = ArchiveStream {
        pending,
        current: Cursor::new(Vec::new()),
    };
    let mut decoder = MultiGzDecoder::new(input).take(asset.bytes + 1);
    let mut output =
        File::create(stage.path.join(&asset.file)).map_err(|_| DownloadError::Storage)?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; TRANSFER_CHUNK];
    let mut size = 0;
    let mut next_check = 0;
    loop {
        let count = decoder
            .read(&mut buffer)
            .map_err(|_| DownloadError::InvalidWeights)?;
        if count == 0 {
            break;
        }
        if size >= next_check {
            check_space(&stage.path, asset.bytes - size)?;
            next_check = size + (1 << 20);
        }
        size += count as u64;
        if size > asset.bytes {
            return Err(DownloadError::InvalidWeights);
        }
        digest.update(&buffer[..count]);
        output
            .write_all(&buffer[..count])
            .map_err(|_| DownloadError::Storage)?;
    }
    if size != asset.bytes || format!("{:x}", digest.finalize()) != asset.sha256 {
        return Err(DownloadError::InvalidWeights);
    }
    output.sync_all().map_err(|_| DownloadError::Storage)?;
    Ok(())
}

async fn receive(
    response: Response,
    stage: Arc<Staging>,
    asset: &'static PinnedAsset,
) -> Result<()> {
    let (sender, pending) = mpsc::channel(2);
    // Keep decompression and filesystem writes off the SDK's RPC thread.
    let writer = tokio::task::spawn_blocking(move || expand(&stage, asset, pending));
    let transfer = send_archive(response, asset, sender).await;
    let written = writer.await.map_err(|_| DownloadError::Storage)?;
    if matches!(transfer, Err(DownloadError::Transfer)) {
        return transfer;
    }
    written?;
    transfer
}

fn prepare(weights: &Weights, dirs: &[PathBuf; 2]) -> Result<Option<(Staging, PathBuf)>> {
    let data_home = &dirs[0];
    let (root, temporary) = weights
        .download_root(data_home)
        .map_err(|_| DownloadError::Memory)?;
    let lock = storage::lock(data_home).map_err(|e| match e.kind() {
        io::ErrorKind::WouldBlock => DownloadError::Busy,
        _ => DownloadError::Storage,
    })?;
    // A PC installer may have finished between the first probe and this lock.
    if weights.verify(data_home, &dirs[1]).is_ok() {
        return Ok(None);
    }
    let managed = if temporary {
        None
    } else {
        storage::models(data_home)
    };
    if let Some(path) = &managed {
        storage::create(path).map_err(|_| DownloadError::Storage)?;
    }
    let root = managed.as_deref().unwrap_or(root);
    let target = downloaded_dir(root);
    match target.symlink_metadata() {
        Ok(_) => return Err(DownloadError::CacheExists),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(_) => return Err(DownloadError::Storage),
    }
    Ok(Some((
        Staging::new(root, temporary, lock, data_home)?,
        target,
    )))
}

pub(crate) async fn install(
    host: &HostLink,
    vpn_only: bool,
    route: RouteKind,
    weights: Weights,
    dirs: [PathBuf; 2],
) -> Result<()> {
    let prepared = tokio::task::spawn_blocking(move || prepare(&weights, &dirs))
        .await
        .map_err(|_| DownloadError::Storage)??;
    let Some((stage, target)) = prepared else {
        return Ok(());
    };
    let stage = Arc::new(stage);
    for asset in standard_assets() {
        let transfer = || async {
            let response = fetch(host, vpn_only, route, asset).await?;
            receive(response, stage.clone(), asset).await
        };
        if let Err(error) = transfer().await {
            if !matches!(error, DownloadError::Transfer) {
                return Err(error);
            }
            transfer().await?;
        }
    }
    check_space(&stage.path, 0)?;
    #[cfg(unix)]
    File::open(&stage.path)
        .and_then(|f| f.sync_all())
        .map_err(|_| DownloadError::Storage)?;
    fs::rename(&stage.path, &target).map_err(|_| DownloadError::Storage)?;
    #[cfg(unix)]
    if let Some(parent) = target.parent() {
        File::open(parent)
            .and_then(|f| f.sync_all())
            .map_err(|_| DownloadError::Storage)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::GzEncoder};
    use jarvis_plugin_sdk::json;

    #[test]
    fn reserve_covers_remaining_bytes_and_final_publication() {
        let pair: u64 = standard_assets().iter().map(|a| a.bytes).sum();
        assert!(check_budget(pair + (8 << 20), pair).is_ok());
        assert!(matches!(
            check_budget(pair + (8 << 20) - 1, pair),
            Err(DownloadError::Space { .. })
        ));
        assert!(check_budget((8 << 20) - 1, 0).is_err());
        assert!(check_budget(8 << 20, 0).is_ok());
    }

    #[test]
    fn route_and_redirect_rules_fail_closed() {
        assert!(matches!(Route::parse(json!({}), false), Ok(Route::Direct)));
        assert!(matches!(
            Route::parse(json!({}), true),
            Err(DownloadError::VpnRequired)
        ));
        assert!(Route::Direct.client(RouteKind::Vpn).is_err());
        for reply in [
            json!(null),
            json!({"error":"denied"}),
            json!({"socks":"192.0.2.10:1080","user":"u","pass":"p"}),
            json!({"socks":"127.0.0.1:1080","user":"u"}),
        ] {
            assert!(Route::parse(reply, false).is_err());
        }
        assert!(check_url(&Url::parse("https://us.aws.cdn.hf.co/example").unwrap()).is_ok());
        for url in [
            "http://huggingface.co/example",
            "https://huggingface.co.example.org/",
            "https://huggingface.co:444/",
            "https://user@huggingface.co/",
        ] {
            assert!(check_url(&Url::parse(url).unwrap()).is_err());
        }
    }

    #[test]
    fn unpacking_checks_crc_and_uncompressed_size_before_publish() {
        let root =
            std::env::temp_dir().join(format!("tinyasr-download-test-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let lock_path = root.join("lock");
        let stage = Staging::new(&root, false, File::create(&lock_path).unwrap(), &root)
            .ok()
            .unwrap();
        let body = b"tinyasr stage test";
        let mut asset = PinnedAsset {
            file: standard_assets()[0].file.clone(),
            bytes: body.len() as u64,
            sha256: format!("{:x}", Sha256::digest(body)),
            url: String::new(),
            gzip_bytes: 0,
            gzip_sha256: String::new(),
        };
        let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
        gzip.write_all(body).unwrap();
        let compressed = gzip.finish().unwrap();
        let feed = |bytes: Vec<u8>| {
            let (sender, receiver) = mpsc::channel(1);
            sender.try_send(bytes).unwrap();
            receiver
        };
        assert!(expand(&stage, &asset, feed(compressed.clone())).is_ok());
        let mut damaged = compressed.clone();
        damaged.truncate(damaged.len() - 1);
        assert!(expand(&stage, &asset, feed(damaged)).is_err());
        asset.bytes -= 1;
        assert!(expand(&stage, &asset, feed(compressed)).is_err());
        assert!(!downloaded_dir(&root).exists());
        drop(stage);
        fs::remove_file(lock_path).unwrap();
        fs::remove_dir(root).unwrap();
    }
}
