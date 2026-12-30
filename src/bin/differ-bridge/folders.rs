use super::{Config, Library};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    io::Write,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Folder {
    path: PathBuf,
    enabled: bool,
}

impl Config {
    fn kind(&self, path: &Path) -> &'static str {
        if self.input.as_deref() == Some(path) {
            "input"
        } else if self.output.as_deref() == Some(path) {
            "output"
        } else {
            "library"
        }
    }

    fn folders(&self) -> Vec<Folder> {
        self.selection.clone().unwrap_or_else(|| {
            self.output
                .iter()
                .chain(&self.input)
                .chain(&self.libraries)
                .map(|p| Folder {
                    path: p.clone(),
                    enabled: true,
                })
                .collect()
        })
    }

    pub fn describe(&self) -> Value {
        let folders = self
            .folders()
            .into_iter()
            .map(|f| json!({"kind":self.kind(&f.path),"path":f.path,"enabled":f.enabled}))
            .collect::<Vec<_>>();
        json!({"status":"ready","folders":folders})
    }

    pub fn active(&self) -> Vec<Library> {
        self.folders()
            .into_iter()
            .filter(|f| f.enabled)
            .map(|f| {
                Library::new(
                    self.kind(&f.path),
                    dunce::canonicalize(&f.path).unwrap_or(f.path),
                )
            })
            .collect()
    }

    pub fn save(&mut self, path: &Path, mut folders: Vec<Folder>) -> Result<Value> {
        if !folders.iter().any(|f| f.enabled) {
            return Ok(json!({"status":"empty"}));
        }
        let mut seen = std::collections::HashSet::new();
        for (i, f) in folders.iter_mut().enumerate() {
            if !f.path.is_absolute() || (f.enabled && !f.path.is_dir()) {
                return Ok(json!({"status":"invalid","index":i}));
            }
            let canonical = dunce::canonicalize(&f.path).unwrap_or_else(|_| f.path.clone());
            if !seen.insert(canonical.to_string_lossy().to_lowercase()) {
                return Ok(json!({"status":"duplicate","index":i}));
            }
            if self.kind(&f.path) == "library" {
                f.path = canonical;
            }
        }
        // Keep both upload mappings available for re-enabling from settings.
        for p in self.output.iter().chain(&self.input) {
            ensure!(folders.iter().any(|f| &f.path == p));
        }
        let next = Self {
            selection: Some(folders),
            libraries: vec![],
            ..self.clone()
        };
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        serde_json::to_writer_pretty(&mut tmp, &next)?;
        tmp.flush()?;
        tmp.persist(path)?;
        *self = next;
        Ok(self.describe())
    }
}

#[cfg(windows)]
pub fn pick() -> Result<Value> {
    use windows::{
        Win32::{
            Foundation::{ERROR_CANCELLED, HWND},
            System::Com::*,
            UI::Shell::*,
        },
        core::w,
    };
    struct Apartment;
    impl Drop for Apartment {
        fn drop(&mut self) {
            unsafe { CoUninitialize() }
        }
    }
    // One short-lived Native Messaging process owns the dialog. The long-lived
    // model process remains available while the user selects directories.
    unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED).ok()?;
        let _guard = Apartment;
        let dialog: IFileOpenDialog =
            CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
        dialog.SetOptions(
            FOS_PICKFOLDERS
                | FOS_ALLOWMULTISELECT
                | FOS_FORCEFILESYSTEM
                | FOS_PATHMUSTEXIST
                | FOS_DONTADDTORECENT,
        )?;
        dialog.SetTitle(w!("选择本地查重目录（可按 Ctrl 多选）"))?;
        let owner = std::env::args()
            .find_map(|arg| arg.strip_prefix("--parent-window=")?.parse::<isize>().ok())
            .filter(|n| *n != 0)
            .map(|n| HWND(n as _));
        if let Err(e) = dialog.Show(owner) {
            if e.code() == ERROR_CANCELLED.to_hresult() {
                return Ok(json!({"status":"cancelled"}));
            }
            return Err(e.into());
        }
        let items = dialog.GetResults()?;
        let mut paths = Vec::new();
        for i in 0..items.GetCount()? {
            let ptr = items.GetItemAt(i)?.GetDisplayName(SIGDN_FILESYSPATH)?;
            let name = ptr.to_string();
            CoTaskMemFree(Some(ptr.0.cast()));
            paths.push(name?);
        }
        Ok(json!({"status":"ready","paths":paths}))
    }
}

#[cfg(not(windows))]
pub fn pick() -> Result<Value> {
    Ok(json!({"status":"unavailable"}))
}
