//! Launch a real GPUI window against disposable synthetic data. No user images.
use std::{env, fs, process::Command};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let exe = env::current_exe()?
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join(format!("differ{}", env::consts::EXE_SUFFIX));
    let tmp = tempfile::tempdir()?;
    let a = tmp.path().join("A");
    let b = tmp.path().join("B");
    fs::create_dir(&a)?;
    fs::create_dir(&b)?;
    for i in 0..2048u32 {
        let path = a.join(format!("image_{i:04}.jpg"));
        if i < 128 {
            let image = image::RgbImage::from_fn(640, 420, |x, y| {
                let dx = x as i32 - (i * 13 % 510 + 64) as i32;
                let dy = y as i32 - (i * 17 % 200 + 60) as i32;
                let shade = if dx * dx + dy * dy < 3025 {
                    250
                } else if y > 250 + (x + i * 17) % 91 {
                    30
                } else {
                    140
                };
                image::Rgb([
                    ((i * 43 + x / 10) % 256) as u8,
                    ((i * 71 + y / 4) % 256) as u8,
                    shade,
                ])
            });
            image.save(&path)?;
            if i < 32 {
                fs::copy(&path, b.join(format!("copy_{i:04}.jpg")))?;
            }
        } else {
            fs::copy(a.join(format!("image_{:04}.jpg", i % 128)), path)?;
        }
    }
    let cancel = env::args().nth(1).as_deref() == Some("--cancel");
    let mut command = Command::new(exe);
    command.arg(a).arg("--bench-ui").arg(b);
    if cancel {
        command.arg("--cancel");
    }
    let run = command.output()?;
    let report = String::from_utf8(run.stdout)?;
    print!("{report}");
    if !run.status.success()
        || report.contains("FAILED")
        || (cancel && !report.contains("cancelled_cached="))
        || ![
            "library_drag=true",
            "results_drag=true",
            "compare_exact=true",
            "cross_search_exact=true",
            "cross_snapshot=true",
            "backend=rust-cuda finished",
        ]
        .iter()
        .all(|s| report.contains(s))
    {
        eprintln!("{}", String::from_utf8_lossy(&run.stderr));
        return Err("window benchmark did not complete all checks".into());
    }
    Ok(())
}
