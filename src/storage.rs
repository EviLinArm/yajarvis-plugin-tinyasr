//! YaJarvis skips *.tmp directories in backups, preserves the entire
//! data directory during updates and removes it even if the plugin is stopped.
//! Paths come from the host's working directory, never from restored JSON.
use crate::config::{Weights, downloaded_dir, revision, standard_assets};
use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const ID: &str = "tinyasr-classic";
pub const MODELS: &str = "models.tmp";
const LOCK: &str = ".tinyasr-v2.lock";

pub fn models(data: &Path) -> Option<PathBuf> {
    let data = data.canonicalize().ok()?;
    if !data.ends_with("plugins/tinyasr-classic/data") {
        return None; // standalone RPC harness with explicit model directories
    }
    Some(data.join(MODELS))
}

pub fn previous_root(data: &Path) -> Option<PathBuf> {
    let root = models(data)?;
    let host = root.ancestors().nth(4)?;
    // Use the station's /data/opt also when /data resolves to /bkupgrade/data.
    // Keep independent non-station hosts isolated from one another.
    let base = if host.file_name()? == "jarvisd" {
        host.parent()?
    } else {
        host
    };
    Some(base.join(ID).join("models"))
}

pub fn owner() -> String {
    format!("{ID}/weights/{}", revision())
}

fn real_dir(path: &Path) -> io::Result<()> {
    if path.symlink_metadata()?.is_dir() {
        Ok(())
    } else {
        Err(io::Error::other("unsafe model directory"))
    }
}

fn parent(root: &Path) -> io::Result<&Path> {
    root.parent()
        .ok_or_else(|| io::Error::other("invalid storage root"))
}

fn validate(root: &Path) -> io::Result<()> {
    real_dir(parent(root)?)?;
    real_dir(root)
}

pub fn create(root: &Path) -> io::Result<()> {
    real_dir(parent(root)?)?;
    let mut builder = fs::DirBuilder::new();
    builder.recursive(false);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    if let Err(err) = builder.create(root)
        && err.kind() != ErrorKind::AlreadyExists
    {
        return Err(err);
    }
    real_dir(root)
}

fn marked(dir: &Path) -> bool {
    let marker = dir.join(".owner");
    let expected = owner();
    real_dir(dir).is_ok()
        && marker
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() == expected.len() as u64)
        && fs::read(marker).is_ok_and(|v| v == expected.as_bytes())
}

pub fn lock(data: &Path) -> io::Result<File> {
    let path = data.join(LOCK);
    if path.symlink_metadata().is_ok_and(|m| !m.is_file()) {
        return Err(io::Error::other("invalid storage lock"));
    }
    let f = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    fs2::FileExt::try_lock_exclusive(&f)?;
    Ok(f)
}

pub fn published(root: &Path) -> Option<PathBuf> {
    validate(root).ok()?;
    let dir = downloaded_dir(root);
    (marked(&dir)
        && standard_assets().iter().all(|a| {
            dir.join(&a.file)
                .symlink_metadata()
                .is_ok_and(|m| m.is_file())
        }))
    .then_some(dir)
}

fn info(data: &Path) -> io::Result<()> {
    let bytes = serde_json::to_vec(&serde_json::json!({
        "plugin":ID, "revision": revision(),
        "assets": standard_assets().iter().map(|a| serde_json::json!({
            "file":a.file, "bytes":a.bytes, "sha256":a.sha256
        })).collect::<Vec<_>>()
    }))?;
    let name = data.join("model-info.json");
    if let Ok(meta) = name.symlink_metadata() {
        if !meta.is_file() || meta.len() > 4096 {
            return Ok(());
        }
        let old = fs::read(&name)?;
        if old == bytes
            || !serde_json::from_slice::<serde_json::Value>(&old).is_ok_and(|v| v["plugin"] == ID)
        {
            return Ok(());
        }
    }
    let tmp = data.join(format!("model-info-{}.write", std::process::id()));
    let mut file = File::create_new(&tmp)?;
    let write = (|| {
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, name)
    })();
    if write.is_err() {
        let _ = fs::remove_file(tmp);
    }
    write
}

#[cfg(unix)]
fn link(data: &Path, target: &Path, replace: bool) -> io::Result<()> {
    use std::os::unix::fs::symlink;
    let dst = data.join(target.file_name().ok_or(ErrorKind::InvalidInput)?);
    if !replace {
        if dst.symlink_metadata().is_ok() {
            return Ok(());
        }
        return symlink(target, dst);
    }
    let tmp = data.join(format!(".tinyasr-link-{}.tmp", std::process::id()));
    symlink(target, &tmp)?;
    let result = fs::rename(&tmp, dst);
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

// Called under the installation lock. Publish verified hard links before
// replacing any legacy name. A restart can resume a partially linked pair.
#[cfg(unix)]
fn publish(source: &Path, root: &Path, weights: &Weights) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let dst = downloaded_dir(root);
    weights
        .verify_pair(source, source)
        .map_err(|_| io::Error::other("legacy weights not verified"))?;
    create(root)?;
    if !dst.try_exists()? {
        let stage = root.join(format!(".migrate-{}", revision()));
        // A crash before publishing leaves only links, never a second copy.
        if !stage.try_exists()? {
            fs::create_dir(&stage)?;
            fs::write(stage.join(".owner"), owner())?;
        }
        if !marked(&stage) {
            return Err(io::Error::other("unknown migration"));
        }
        for a in standard_assets() {
            let src = source.join(&a.file);
            let tmp = stage.join(&a.file);
            let meta = src.symlink_metadata()?;
            if !meta.is_file() {
                return Err(io::Error::other("not a regular file"));
            }
            if !tmp.try_exists()? {
                fs::hard_link(&src, &tmp)?;
            }
            let copy = tmp.symlink_metadata()?;
            if meta.dev() != copy.dev() || meta.ino() != copy.ino() {
                return Err(io::Error::other("conflicting migration"));
            }
        }
        File::open(&stage)?.sync_all()?;
        fs::rename(&stage, &dst)?;
        File::open(root)?.sync_all()?;
    } else if published(root).is_none() || weights.verify_pair(&dst, &dst).is_err() {
        return Err(io::Error::other("model destination conflict"));
    }
    Ok(())
}

// A power loss can interrupt unlinking the former names after publication.
// Only resume if every remaining weight is the same file as its verified replacement.
#[cfg(unix)]
fn resume_retirement(old: &Path, root: &Path, weights: &Weights) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let conflict = || io::Error::other("unverified external weights");
    let dst = published(root).ok_or_else(conflict)?;
    if !marked(old) || weights.verify_pair(&dst, &dst).is_err() {
        return Err(conflict());
    }
    for asset in standard_assets() {
        let file = old.join(&asset.file);
        match file.symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
            Ok(m) => {
                let replacement = dst.join(&asset.file).symlink_metadata()?;
                if !m.is_file() || m.dev() != replacement.dev() || m.ino() != replacement.ino() {
                    return Err(conflict());
                }
            }
        }
    }
    Ok(())
}

#[cfg(unix)]
fn migrate(data: &Path, root: &Path, weights: &Weights) -> io::Result<()> {
    let dst = downloaded_dir(root);
    let external = previous_root(data).ok_or(ErrorKind::InvalidInput)?;
    let old_pair = downloaded_dir(&external);
    let mut retire = false;
    match validate(&external) {
        Ok(()) => {
            // Old interrupted downloads also live outside the package.
            crate::download::clear_interrupted_staging(&external, &owner())
                .map_err(|_| io::Error::other("old staging cleanup failed"))?;
            if old_pair.symlink_metadata().is_ok() {
                if published(&external).is_some() {
                    publish(&old_pair, root, weights)?;
                } else {
                    resume_retirement(&old_pair, root, weights)?;
                }
                retire = true;
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let legacy = data.join(format!("tinyasr-{}", revision()));
    let panel = downloaded_dir(data);
    for source in [data, legacy.as_path(), panel.as_path()] {
        if real_dir(source).is_err() {
            continue;
        }
        let regular = |name: &str| {
            source
                .join(name)
                .symlink_metadata()
                .is_ok_and(|m| m.is_file())
        };
        let local_pair = standard_assets().iter().any(|a| regular(&a.file));
        if !retire && !local_pair {
            continue;
        }
        if local_pair {
            if !standard_assets().iter().all(|a| {
                regular(&a.file)
                    || fs::read_link(source.join(&a.file)).is_ok_and(|p| {
                        p == dst.join(&a.file) || (retire && p == old_pair.join(&a.file))
                    })
            }) {
                return Err(io::Error::other("unknown legacy link"));
            }
            publish(source, root, weights)?;
        }
        for a in standard_assets() {
            let target = dst.join(&a.file);
            let old_link = retire
                && fs::read_link(source.join(&a.file)).is_ok_and(|p| p == old_pair.join(&a.file));
            if (local_pair && regular(&a.file)) || old_link {
                link(source, &target, true)?;
            }
        }
        File::open(source)?.sync_all()?;
    }
    if retire {
        // The old release created links in data and in its version directories.
        // Remove only the verified external pair after all those links are safe.
        remove_pair(&old_pair)?;
        remove_empty(&external)?;
        remove_empty(parent(&external)?)?;
    }
    Ok(())
}

#[cold]
pub fn reconcile(data: &Path, weights: &Weights) -> io::Result<()> {
    let Some(root) = models(data) else {
        return Ok(());
    };
    if weights.check_download().is_err() || weights.temporary() {
        return Ok(());
    }
    let _lock = lock(data)?;
    if root.symlink_metadata().is_ok() {
        validate(&root)?;
    }
    #[cfg(unix)]
    migrate(data, &root, weights)?;
    Ok(())
}

// Only record the revision after verification. Metadata from a restored
// archive is informational and can never select a path or authorize deletion.
pub fn record(data: &Path, paths: &[PathBuf; 2]) -> io::Result<()> {
    let Some(root) = models(data) else {
        return Ok(());
    };
    let dst = downloaded_dir(&root);
    if paths[0].parent() != Some(dst.as_path()) {
        return Ok(());
    }
    let _lock = lock(data)?;
    if published(&root).is_none() {
        return Err(io::Error::other("missing weights"));
    }
    info(data)?;
    #[cfg(unix)]
    for path in paths {
        link(data, path, false)?;
    }
    Ok(())
}

// Never recurse through arbitrary directories, even inside our own namespace.
#[cold]
pub fn uninstall(data: &Path) -> io::Result<()> {
    let Some(root) = models(data) else {
        return Ok(());
    };
    // Cancellation drops the download task first. Let its blocking writer
    // release the shared lock, staying within the host's six-second deadline.
    let started = Instant::now();
    let _lock = loop {
        match lock(data) {
            Err(e)
                if e.kind() == ErrorKind::WouldBlock
                    && started.elapsed() < Duration::from_secs(2) =>
            {
                std::thread::sleep(Duration::from_millis(25));
            }
            result => break result?,
        }
    };
    match validate(&root) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        result => result?,
    }
    crate::download::clear_interrupted_staging(&root, &owner())
        .map_err(|_| io::Error::other("staging cleanup failed"))?;
    let dst = downloaded_dir(&root);
    if dst.symlink_metadata().is_ok() {
        if published(&root).is_none() || Weights::default().verify_pair(&dst, &dst).is_err() {
            return Err(io::Error::other("unverified files preserved"));
        }
        remove_pair(&dst)?;
    }
    remove_empty(&root)
}

fn remove_pair(dir: &Path) -> io::Result<()> {
    for a in standard_assets() {
        if let Err(e) = fs::remove_file(dir.join(&a.file))
            && e.kind() != ErrorKind::NotFound
        {
            return Err(e);
        }
    }
    fs::remove_file(dir.join(".owner"))?;
    remove_empty(dir)
}

fn remove_empty(dir: &Path) -> io::Result<()> {
    if fs::read_dir(dir)?.next().is_none() {
        fs::remove_dir(dir)?;
    }
    Ok(())
}
