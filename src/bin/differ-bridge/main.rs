//! Only explicit deep queries load CUDA. No listener, no web API.
mod folders;
mod library;
mod quick;
mod verify;

use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use differ::{dinov3::InferenceBackend, model, services::similarity_service as sim};
use library::Library;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    path::PathBuf,
};

const MAX_IMAGE: usize = 32 << 20;

#[derive(Clone, PartialEq, Deserialize, serde::Serialize)]
struct Config {
    origin: String,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    #[serde(default)]
    libraries: Vec<PathBuf>,
    selection: Option<Vec<folders::Folder>>,
}
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum Request {
    Folders,
    Pick,
    Configure {
        folders: Vec<folders::Folder>,
    },
    Status,
    Refresh,
    Step {
        #[serde(default)]
        idle: bool,
    },
    Probe {
        size: u64,
        digest: String,
        pid: Option<String>,
        #[serde(default)]
        deep: bool,
    },
    Query {
        data: String,
        #[serde(default)]
        deep: bool,
        pid: Option<String>,
    },
    Saved {
        folder: String,
        name: String,
        #[serde(default)]
        subfolder: String,
        digest: String,
        pid: Option<String>,
    },
}

struct Host {
    libraries: Vec<Library>,
    model: Option<Box<dyn InferenceBackend>>,
    print: Option<([u8; 32], Option<verify::Print>)>,
    recent: Option<([u8; 32], Vec<f32>)>,
}

impl Host {
    fn new(cfg: &Config) -> Self {
        Self {
            libraries: cfg.active(),
            model: None,
            recent: None,
            print: None,
        }
    }

    fn handle(&mut self, req: Request) -> Result<Value> {
        if matches!(req, Request::Status) {
            return Ok(
                json!({"status":"ready", "libraries":self.libraries.len(), "warm":self.model.is_some(),
                "folders":self.libraries.iter().map(|l|l.kind).collect::<Vec<_>>()}),
            );
        }
        match req {
            Request::Status | Request::Folders | Request::Pick | Request::Configure { .. } => {
                unreachable!()
            }
            Request::Refresh | Request::Step { .. } => {
                let idle = matches!(req, Request::Step { idle: true });
                if matches!(req, Request::Refresh) {
                    for lib in &mut self.libraries {
                        lib.scan(true)?;
                    }
                }
                if let Some(lib) = self.libraries.iter_mut().find(|l| l.quick.remaining() > 0) {
                    lib.quick.step(
                        lib.root.to_str().unwrap(),
                        std::time::Duration::from_millis(if idle { 0 } else { 45 }),
                    )?;
                }
                let remaining: usize = self.libraries.iter().map(|l| l.quick.remaining()).sum();
                let failed: usize = self.libraries.iter().map(|l| l.quick.failed).sum();
                Ok(json!({"status":"ready","remaining":remaining,"failed":failed}))
            }
            Request::Probe {
                size,
                digest,
                pid,
                deep,
            } => {
                ensure!((1..=MAX_IMAGE as u64).contains(&size) && digest.len() == 64);
                self.lookup(size, &digest, verified_pid(pid.as_deref()), deep, None)
            }
            Request::Saved {
                folder,
                name,
                subfolder,
                digest,
                pid,
            } => {
                ensure!(matches!(folder.as_str(), "input" | "output"));
                let Some(lib) = self.libraries.iter_mut().find(|l| l.kind == folder) else {
                    return Ok(json!({"status":"unmapped"}));
                };
                let path = lib.saved_path(&subfolder, &name)?;
                let path = path.to_str().unwrap();
                let identity = || {
                    differ::services::cache_service::file_identity(path).map_err(anyhow::Error::msg)
                };
                let before = identity()?;
                let bytes = verify::read(std::path::Path::new(path))?;
                let hash = Sha256::digest(&bytes);
                ensure!(format!("{hash:x}") == digest && before == identity()?);
                let hash: [u8; 32] = hash.into();
                let vector = self
                    .recent
                    .as_ref()
                    .filter(|(h, _)| *h == hash)
                    .map(|(_, v)| v.as_slice());
                let sig = fingerprint(&mut self.print, hash, &bytes).map(verify::Print::signature);
                lib.quick.insert(
                    lib.root.to_str().unwrap(),
                    path,
                    before,
                    verified_pid(pid.as_deref()),
                    sig,
                    vector,
                )?;
                lib.update_model(path, vector);
                Ok(json!({"status":"indexed"}))
            }
            Request::Query { data, pid, deep } => {
                let bytes = STANDARD.decode(data)?;
                ensure!(!bytes.is_empty() && bytes.len() <= MAX_IMAGE);
                let digest = format!("{:x}", Sha256::digest(&bytes));
                self.lookup(
                    bytes.len() as u64,
                    &digest,
                    verified_pid(pid.as_deref()),
                    deep,
                    Some(&bytes),
                )
            }
        }
    }

    fn lookup(
        &mut self,
        size: u64,
        digest: &str,
        pid: Option<&str>,
        deep: bool,
        bytes: Option<&[u8]>,
    ) -> Result<Value> {
        let mut incomplete = self.libraries.is_empty();
        let mut pending = 0;
        let mut visual = false;
        for lib in &mut self.libraries {
            if lib.scan(false).is_err() {
                incomplete = true;
                continue;
            }
            if lib.quick.exact(size, digest) {
                return Ok(json!({"status":"duplicate","reason":"bytes","score":1}));
            }
            pending += lib.quick.remaining() + lib.quick.failed;
            visual |= lib.quick.has_candidates(pid);
        }
        if (deep || visual) && bytes.is_none() {
            return Ok(json!({"status":"needImage"}));
        }
        if !deep {
            if visual {
                let data = bytes.unwrap();
                if let Some(q) = fingerprint(&mut self.print, Sha256::digest(data).into(), data)
                    && self.libraries.iter().any(|lib| lib.quick.visual(q, pid))
                {
                    return Ok(json!({"status":"duplicate","reason":"visual"}));
                }
            }
            let status = if incomplete {
                "unavailable"
            } else if pending > 0 {
                "partial"
            } else {
                "missing"
            };
            return Ok(json!({"status":status,"remaining":pending}));
        }
        let bytes = bytes.unwrap();
        if self.model.is_none() {
            let path = model::resolve_model_path("rust-cuda", None).map_err(anyhow::Error::msg)?;
            self.model =
                Some(model::create_backend("rust-cuda", &path).map_err(anyhow::Error::msg)?);
        }
        let model = self.model.as_deref().unwrap();
        let vector = features(model, &mut self.recent, Sha256::digest(bytes).into(), bytes)?;
        let mut best = 0.0f32;
        for lib in &mut self.libraries {
            if lib.refresh(model).is_err() {
                incomplete = true;
                continue;
            }
            incomplete |= lib.incomplete;
            let (confirmed, score) = lib.match_image(bytes, &vector, pid)?;
            best = best.max(score);
            if confirmed {
                return Ok(json!({"status":"duplicate","reason":"visual","score":score}));
            }
        }
        let status = if best >= 0.90 {
            "similar"
        } else if incomplete {
            "unavailable"
        } else {
            "missing"
        };
        Ok(json!({"status":status,"score":best}))
    }
}

fn fingerprint<'a>(
    cache: &'a mut Option<([u8; 32], Option<verify::Print>)>,
    hash: [u8; 32],
    bytes: &[u8],
) -> Option<&'a verify::Print> {
    if cache.as_ref().is_none_or(|(h, _)| *h != hash) {
        *cache = Some((hash, verify::Print::new(bytes)));
    }
    cache.as_ref()?.1.as_ref()
}

fn verified_pid(pid: Option<&str>) -> Option<&str> {
    pid.filter(|p| (16..=64).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_alphanumeric()))
}

fn features(
    model: &dyn InferenceBackend,
    recent: &mut Option<([u8; 32], Vec<f32>)>,
    hash: [u8; 32],
    bytes: &[u8],
) -> Result<Vec<f32>> {
    if let Some((h, v)) = recent
        && *h == hash
    {
        return Ok(v.clone());
    }
    let v = sim::extract_query_bytes(model, bytes).map_err(anyhow::Error::msg)?;
    *recent = Some((hash, v.clone()));
    Ok(v)
}

fn serve(
    path: PathBuf,
    mut cfg: Config,
    mut reader: impl Read,
    mut writer: impl Write,
) -> Result<()> {
    let mut host = Host::new(&cfg);
    let mut header = [0u8; 4];
    while reader.read_exact(&mut header).is_ok() {
        let len = u32::from_le_bytes(header) as usize;
        ensure!((1..=46 << 20).contains(&len));
        let mut frame = vec![0; len];
        reader.read_exact(&mut frame)?;
        // Only the options page requests directory names. Image queries never return paths.
        let msg: Value = serde_json::from_slice(&frame)?;
        let id = msg["id"].as_u64().unwrap_or_default();
        let mut response = serde_json::from_value(msg)
            .ok()
            .and_then(|r| {
                let disk: Config = serde_json::from_slice(&fs::read(&path).ok()?).ok()?;
                if disk.origin != cfg.origin {
                    return None;
                }
                if disk != cfg {
                    cfg = disk;
                    host.libraries = cfg.active();
                }
                match r {
                    Request::Folders => Some(cfg.describe()),
                    Request::Pick => folders::pick().ok(),
                    Request::Configure { folders } => {
                        let reply = cfg.save(&path, folders).ok()?;
                        if reply["status"] == "ready" {
                            host.libraries = cfg.active();
                        }
                        Some(reply)
                    }
                    _ => host.handle(r).ok(),
                }
            })
            .unwrap_or_else(|| json!({"status":"unavailable"}));
        response["id"] = json!(id);
        let bytes = serde_json::to_vec(&response)?;
        writer.write_all(&(bytes.len() as u32).to_le_bytes())?;
        writer.write_all(&bytes)?;
        writer.flush()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let path = std::env::current_exe()?.with_file_name("differ-bridge.json");
    let cfg: Config = serde_json::from_slice(&fs::read(&path)?)?;
    ensure!(std::env::args().nth(1).as_deref() == Some(cfg.origin.as_str()));
    serve(path, cfg, io::stdin().lock(), io::stdout().lock())
}
