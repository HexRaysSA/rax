use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT: AtomicU64 = AtomicU64::new(0);
pub(crate) struct TestFile {
    pub path: PathBuf,
    pub dir: PathBuf,
}
impl TestFile {
    pub(crate) fn new(bytes: &[u8], size: u64) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rax-selected-file-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let value = Self {
            path: dir.join("backing"),
            dir,
        };
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&value.path)
            .unwrap();
        std::io::Write::write_all(&mut file, bytes).unwrap();
        file.set_len(size).unwrap();
        value
    }
}
impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
