use std::process::{Command, Stdio};

#[test]
fn refuses_changed_or_missing_pinned_descriptor() {
    for (name, reason) in [
        ("missing", "missing pinned descriptor"),
        ("qwen38-27b-nvfp4", "descriptor checksum mismatch"),
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_pqnld-rs"))
            .args([
                "--descriptor",
                name,
                "--models-dir",
                "models",
                "--port",
                "0",
            ])
            .env("PQNLD_DESCRIPTOR_SHA256", "a".repeat(64))
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        for _ in 0..100 {
            if child.try_wait().unwrap().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        if child.try_wait().unwrap().is_none() {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("served with invalid descriptor");
        }
        let result = child.wait_with_output().unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains(reason));
    }
}
