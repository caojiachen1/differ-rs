//! One native messaging connection owns one warm model. No listener, no web API.
mod folders;
mod library;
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
    Query {
        data: String,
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
    recent: Option<([u8; 32], Vec<f32>)>,
}

impl Host {
    fn new(cfg: &Config) -> Self {
        Self {
            libraries: cfg.active(),
            model: None,
            recent: None,
        }
    }

    fn handle(&mut self, req: Request) -> Result<Value> {
        if matches!(req, Request::Status) {
            return Ok(
                json!({"status":"ready", "libraries":self.libraries.len(), "warm":self.model.is_some(),
                "folders":self.libraries.iter().map(|l|l.kind).collect::<Vec<_>>()}),
            );
        }
        if self.model.is_none() {
            let path = model::resolve_model_path("rust-cuda", None).map_err(anyhow::Error::msg)?;
            self.model =
                Some(model::create_backend("rust-cuda", &path).map_err(anyhow::Error::msg)?);
        }
        let model = self.model.as_deref().unwrap();
        match req {
            Request::Status | Request::Folders | Request::Pick | Request::Configure { .. } => {
                unreachable!()
            }
            Request::Refresh => {
                for lib in &mut self.libraries {
                    lib.refresh(model, true)?;
                }
                Ok(json!({"status":"ready"}))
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
                let bytes = verify::read(&path)?;
                let hash = Sha256::digest(&bytes);
                ensure!(format!("{hash:x}") == digest);
                let vector = features(model, &mut self.recent, hash.into(), &bytes)?;
                lib.insert(path, vector, verified_pid(pid.as_deref()))?;
                Ok(json!({"status":"indexed"}))
            }
            Request::Query { data, pid } => {
                let bytes = STANDARD.decode(data)?;
                ensure!(!bytes.is_empty() && bytes.len() <= MAX_IMAGE);
                let hash = Sha256::digest(&bytes).into();
                let mut incomplete = false;
                let mut best = 0.0f32;
                for lib in &mut self.libraries {
                    if lib.refresh(model, false).is_err() {
                        incomplete = true;
                        continue;
                    }
                    incomplete |= lib.incomplete;
                    if lib.exact(&bytes) {
                        return Ok(json!({"status":"duplicate","reason":"bytes","score":1}));
                    }
                    let vector = features(model, &mut self.recent, hash, &bytes)?;
                    let (confirmed, score) =
                        lib.match_image(&bytes, &vector, verified_pid(pid.as_deref()))?;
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
    }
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
