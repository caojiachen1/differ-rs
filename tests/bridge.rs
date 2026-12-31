//! Synthetic images only. Does not use installed Native Host config.
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Cursor, Read, Write},
    process::{Child, Command, Stdio},
};

fn send(child: &mut Child, mut req: Value) -> Value {
    req["id"] = json!(7);
    let msg = serde_json::to_vec(&req).unwrap();
    let stdin = child.stdin.as_mut().unwrap();
    stdin.write_all(&(msg.len() as u32).to_le_bytes()).unwrap();
    stdin.write_all(&msg).unwrap();
    stdin.flush().unwrap();
    let out = child.stdout.as_mut().unwrap();
    let mut len = [0u8; 4];
    out.read_exact(&mut len).unwrap();
    let n = u32::from_le_bytes(len) as usize;
    assert!(n < 1024);
    let mut reply = vec![0; n];
    out.read_exact(&mut reply).unwrap();
    let r: Value = serde_json::from_slice(&reply).unwrap();
    assert_eq!(r["id"], 7);
    assert!(!r.to_string().contains("sample"));
    r
}
fn fixture(n: u32) -> Vec<u8> {
    let img = RgbImage::from_fn(n, n, |x, y| {
        Rgb([
            (x * 255 / n) as u8,
            (y * 255 / n) as u8,
            if x < y { 0 } else { 200 },
        ])
    });
    let mut data = Cursor::new(vec![]);
    img.write_to(&mut data, ImageFormat::Png).unwrap();
    data.into_inner()
}

#[test]
fn native_round_trip() {
    round_trip(false);
}

#[test]
#[ignore = "requires local CUDA and DINOv3 weights"]
fn deep_round_trip() {
    round_trip(true);
}

fn round_trip(deep: bool) {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path();
    let root = base.join("output");
    let input = base.join("input");
    fs::create_dir_all(root.join("nested")).unwrap();
    fs::create_dir(&input).unwrap();
    let bin = base.join("differ-bridge.exe");
    fs::copy(env!("CARGO_BIN_EXE_differ-bridge"), &bin).unwrap();
    let origin = "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/";
    fs::write(
        base.join("differ-bridge.json"),
        json!({"origin":origin,"output":root,"input":input}).to_string(),
    )
    .unwrap();
    let start = || {
        Command::new(&bin)
            .arg(origin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let mut child = start();
    let bytes = fixture(384);
    let query = |bytes: &[u8]| json!({"op":"query","deep":deep,"data":STANDARD.encode(bytes),"pid":"abcdefghijklmnop"});
    assert_eq!(send(&mut child, json!({"op":"status"}))["libraries"], 2);
    assert_eq!(send(&mut child, query(&bytes))["status"], "missing");
    assert_eq!(send(&mut child, json!({"op":"status"}))["warm"], deep);
    let path = root.join("nested/sample.png");
    fs::write(&path, &bytes).unwrap();
    let mut saved = json!({"op":"saved","name":"sample.png","folder":"output","subfolder":"nested","digest":"wrong","pid":"abcdefghijklmnop"});
    assert_eq!(send(&mut child, saved.clone())["status"], "unavailable");
    saved["digest"] = json!(format!("{:x}", Sha256::digest(&bytes)));
    assert_eq!(send(&mut child, saved.clone())["status"], "indexed");
    assert_eq!(send(&mut child, query(&bytes))["reason"], "bytes");
    saved["subfolder"] = json!("../output/nested");
    assert_eq!(send(&mut child, saved)["status"], "unavailable");
    let resized = send(&mut child, query(&fixture(256)));
    assert_eq!(resized["status"], "duplicate", "{resized}");
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    let mut child = start();
    let probe = json!({"op":"probe","deep":deep,"digest":format!("{:x}",Sha256::digest(&bytes)),"size":bytes.len()});
    assert_eq!(send(&mut child, probe)["reason"], "bytes");
    assert_eq!(send(&mut child, query(&bytes))["status"], "duplicate");
    assert_eq!(send(&mut child, json!({"op":"status"}))["warm"], false);
    assert_eq!(send(&mut child, query(&fixture(256)))["reason"], "visual");
    assert_eq!(send(&mut child, json!({"op":"status"}))["warm"], deep);
    let extra = base.join("extra");
    fs::create_dir(&extra).unwrap();
    let mut settings = start();
    let mut folders = send(&mut settings, json!({"op":"folders"}))["folders"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(folders.len(), 2);
    for f in &mut folders {
        f["enabled"] = json!(false);
    }
    let configure = |items: &Vec<Value>| json!({"op":"configure","folders":items});
    assert_eq!(send(&mut settings, configure(&folders))["status"], "empty");
    folders.push(json!({"path":extra,"enabled":true}));
    assert_eq!(send(&mut settings, configure(&folders))["status"], "ready");
    assert_eq!(send(&mut child, query(&bytes))["status"], "missing");
    folders.push(json!({"path":extra,"enabled":true}));
    assert_eq!(
        send(&mut settings, configure(&folders))["status"],
        "duplicate"
    );
    folders.pop();
    folders[0]["enabled"] = json!(true);
    assert_eq!(send(&mut settings, configure(&folders))["status"], "ready");
    assert_eq!(send(&mut child, query(&bytes))["status"], "duplicate");
    drop(settings.stdin.take());
    assert!(settings.wait().unwrap().success());
    fs::remove_file(path).unwrap();
    if !deep {
        let external = root.join("new.png");
        fs::write(&external, fixture(512)).unwrap();
        let mut r = send(&mut child, json!({"op":"refresh"}));
        while r["remaining"].as_u64().unwrap() > 0 {
            r = send(&mut child, json!({"op":"step"}));
        }
        assert_eq!(r["failed"], 0);
        assert_eq!(
            send(
                &mut child,
                json!({"op":"query","data":STANDARD.encode(&bytes)})
            )["reason"],
            "visual"
        );
        assert_eq!(send(&mut child, json!({"op":"status"}))["warm"], false);
        fs::remove_file(external).unwrap();
    }
    assert_eq!(send(&mut child, query(&bytes))["status"], "missing");
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
}
