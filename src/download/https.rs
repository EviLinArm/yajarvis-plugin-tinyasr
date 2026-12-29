//! Single-use HTTP/1 connections. Every hop must use the current YaJarvis route.
use super::{DownloadError, Result, Route};
use http_body_util::{BodyExt, Empty};
use hyper::{
    Request, StatusCode, Uri,
    body::{Body, Bytes, Incoming},
    client::conn::http1,
    header,
};
use hyper_util::{
    client::legacy::connect::{HttpConnector, proxy::SocksV5},
    rt::TokioIo,
};
use iri_string::types::{UriAbsoluteStr, UriReferenceStr};
use std::{sync::Arc, time::Duration};
use tokio::time::{Instant, timeout, timeout_at};
use tokio_rustls::{
    TlsConnector,
    rustls::{ClientConfig, RootCertStore, pki_types::ServerName},
};
use tower_service::Service;

const CONNECT: Duration = Duration::from_secs(8);
const READ: Duration = Duration::from_secs(15);
const TOTAL: Duration = Duration::from_secs(110);

fn check_source(uri: &Uri) -> Result<()> {
    // Check the whole authority, including any userinfo and explicit port.
    let authority = uri.authority().ok_or(DownloadError::Source)?.as_str();
    let host = authority.strip_suffix(":443").unwrap_or(authority);
    if uri.scheme_str() != Some("https")
        || !(host.eq_ignore_ascii_case("huggingface.co")
            || host.eq_ignore_ascii_case("us.aws.cdn.hf.co"))
    {
        return Err(DownloadError::Source);
    }
    Ok(())
}

fn redirect(base: &Uri, location: &str) -> Result<Uri> {
    let base = base.to_string();
    let base = UriAbsoluteStr::new(&base).map_err(|_| DownloadError::Source)?;
    let reference = UriReferenceStr::new(location).map_err(|_| DownloadError::Source)?;
    let resolved = reference.resolve_against(base);
    resolved
        .ensure_rfc3986_normalizable()
        .map_err(|_| DownloadError::Source)?;
    let resolved = resolved.to_string();
    let target = resolved
        .split('#')
        .next()
        .unwrap_or_default()
        .parse()
        .map_err(|_| DownloadError::Source)?;
    check_source(&target)?;
    Ok(target)
}

pub(super) struct Archive {
    body: Incoming,
    deadline: Instant,
}

impl Archive {
    pub(super) fn length(&self) -> Option<u64> {
        self.body.size_hint().exact()
    }

    pub(super) async fn chunk(&mut self) -> Result<Option<Bytes>> {
        loop {
            let deadline = self.deadline.min(Instant::now() + READ);
            let Some(frame) = timeout_at(deadline, self.body.frame())
                .await
                .map_err(|_| DownloadError::Transfer)?
            else {
                return Ok(None);
            };
            if let Ok(bytes) = frame.map_err(|_| DownloadError::Transfer)?.into_data() {
                return Ok(Some(bytes));
            }
        }
    }
}

pub(super) enum Reply {
    Redirect(Uri),
    Ready(Archive),
}

pub(super) fn tls() -> Result<TlsConnector> {
    let roots = RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    #[expect(
        deprecated,
        reason = "Keep the same ring provider as the 1.0.0 static ARM64 build until a replacement is tested on-device"
    )]
    let provider = tokio_rustls::rustls::crypto::ring::default_provider();
    let config = ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(|_| DownloadError::RouteUnavailable)?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(TlsConnector::from(Arc::new(config)))
}

pub(super) async fn get(uri: &Uri, route: Route, tls: &TlsConnector) -> Result<Reply> {
    check_source(uri)?;
    let host = uri.host().ok_or(DownloadError::Source)?;
    let name = ServerName::try_from(host.to_owned()).map_err(|_| DownloadError::Source)?;
    let deadline = Instant::now() + TOTAL;
    let stream = timeout(CONNECT, async {
        let mut tcp = HttpConnector::new();
        tcp.enforce_http(false);
        tcp.set_nodelay(true);
        let socket = match route {
            Route::Direct => tcp
                .call(uri.clone())
                .await
                .map_err(|_| DownloadError::Transfer)?,
            Route::Vpn {
                proxy,
                user,
                password,
            } => SocksV5::new(proxy, tcp)
                .with_auth(user, password)
                .local_dns(false)
                .call(uri.clone())
                .await
                .map_err(|_| DownloadError::Transfer)?,
        };
        tls.connect(name, socket.into_inner())
            .await
            .map_err(|_| DownloadError::Transfer)
    })
    .await
    .map_err(|_| DownloadError::Transfer)??;

    let request = Request::get(uri.path_and_query().map_or("/", |part| part.as_str()))
        .header(header::HOST, host)
        .header(header::ACCEPT_ENCODING, "identity")
        .header(header::ACCEPT, "*/*")
        .header(header::CONNECTION, "close")
        .body(Empty::<Bytes>::new())
        .map_err(|_| DownloadError::Source)?;
    let (mut sender, connection) = http1::handshake(TokioIo::new(stream))
        .await
        .map_err(|_| DownloadError::Transfer)?;
    // No connection pool: dropping the sender and body closes this one request.
    tokio::spawn(connection);
    let response = timeout(READ, sender.send_request(request))
        .await
        .map_err(|_| DownloadError::Transfer)?
        .map_err(|_| DownloadError::Transfer)?;
    if response.status().is_redirection() {
        let location = response
            .headers()
            .get(header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .ok_or(DownloadError::Source)?;
        return redirect(uri, location).map(Reply::Redirect);
    }
    if response.status() != StatusCode::OK {
        return Err(DownloadError::Transfer);
    }
    Ok(Reply::Ready(Archive {
        body: response.into_body(),
        deadline,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_pinned_https_authorities_can_receive_a_request() {
        for value in [
            "https://huggingface.co/path",
            "https://US.AWS.CDN.HF.CO:443/model.gz",
        ] {
            assert!(check_source(&value.parse().unwrap()).is_ok());
        }
        for value in [
            "http://huggingface.co/example",
            "https://huggingface.co.example.org/",
            "https://huggingface.co:444/",
            "https://user@huggingface.co/",
            "https://huggingface.co@us.aws.cdn.hf.co/",
            "https://127.0.0.1/",
            "/relative",
        ] {
            assert!(check_source(&value.parse().unwrap()).is_err(), "{value}");
        }
    }

    #[test]
    fn redirects_resolve_relative_paths_and_preserve_signed_queries() {
        let base = "https://huggingface.co/a/b/file?old".parse().unwrap();
        for (location, expected) in [
            ("../weights.gz", "https://huggingface.co/a/weights.gz"),
            ("/file#ignored", "https://huggingface.co/file"),
            ("?v=2", "https://huggingface.co/a/b/file?v=2"),
            (
                "//us.aws.cdn.hf.co/blob?sig=a%2Fb+%3D&k=2&k=1",
                "https://us.aws.cdn.hf.co/blob?sig=a%2Fb+%3D&k=2&k=1",
            ),
        ] {
            assert_eq!(
                redirect(&base, location).ok().unwrap().to_string(),
                expected
            );
        }
        for location in [
            "//other.invalid/",
            "http://huggingface.co/",
            "file:///bad",
            "https://user@huggingface.co/",
            "https://huggingface.co:80/",
            "https://us.aws.cdn.hf.co.invalid/path",
            "/bad%zz",
        ] {
            assert!(redirect(&base, location).is_err(), "{location}");
        }
    }
}
