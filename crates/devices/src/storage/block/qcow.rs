//! QEMU qcow2 v3 subset for board flash. Standard 64 KiB clusters, 16-bit
//! counts, one refcount block, no snapshots, compression or shared clusters.
//! https://www.qemu.org/docs/master/interop/qcow2.html
use super::*;

const C: u64 = 65536;
const COPIED: u64 = 1 << 63;
const ENTRIES: u64 = C / 8;
const LIMIT: u64 = C / 2;
const MAGIC: u32 = 0x514649fb;

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "unsupported or inconsistent qcow2 overlay",
    )
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes(b[i..i + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_be_bytes(b[i..i + 8].try_into().unwrap())
}
fn read(f: &mut File, pos: u64, buf: &mut [u8]) -> io::Result<()> {
    f.seek(SeekFrom::Start(pos))?;
    f.read_exact(buf)
}
fn write(f: &mut File, pos: u64, buf: &[u8]) -> io::Result<()> {
    f.seek(SeekFrom::Start(pos))?;
    f.write_all(buf)
}
fn table_size(size: u64) -> io::Result<usize> {
    let clusters = size.div_ceil(C);
    let tables = clusters.div_ceil(ENTRIES);
    if size == 0 || clusters + tables + 4 > LIMIT {
        return Err(invalid());
    }
    Ok(tables as usize)
}
fn claim(used: &mut [bool], addr: u64) -> io::Result<()> {
    if addr % C != 0
        || addr / C >= used.len() as u64
        || std::mem::replace(&mut used[(addr / C) as usize], true)
    {
        return Err(invalid());
    }
    Ok(())
}

pub struct Qcow2 {
    file: File,
    base: Raw,
    l1: u64,
    refs: u64,
    tables: Vec<u64>,
    // Zero = backing file, one = explicit zero, otherwise a host file offset.
    map: Vec<u64>,
    used: Vec<bool>,
    failed: bool,
}

impl Qcow2 {
    /// Create a new overlay. The caller must explicitly supply the same raw
    /// backing file on every open. Never follow a path supplied by the image.
    pub fn create(path: &Path, backing: &Path) -> io::Result<Self> {
        let backing = backing.canonicalize()?;
        let base = Raw::open(&backing, true)?;
        let name = backing.to_str().ok_or_else(invalid)?.as_bytes();
        let size = base.capacity();
        let count = table_size(size)?;
        if name.len() > 1023 {
            return Err(invalid());
        }
        let mut h = vec![0; C as usize];
        for (i, n) in [
            (0, MAGIC),
            (4, 3),
            (16, name.len() as u32),
            (20, 16),
            (36, count as u32),
            (56, 1),
            (96, 4),
            (100, 104),
            (104, 0xe2792aca),
            (108, 3),
        ] {
            h[i..i + 4].copy_from_slice(&n.to_be_bytes());
        }
        for (i, n) in [(8, 128u64), (24, size), (40, 3 * C), (48, C)] {
            h[i..i + 8].copy_from_slice(&n.to_be_bytes());
        }
        h[112..115].copy_from_slice(b"raw");
        h[128..128 + name.len()].copy_from_slice(name);
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        file.try_lock()?;
        file.set_len(4 * C)?;
        write(&mut file, C, &(2 * C).to_be_bytes())?;
        write(&mut file, 2 * C, &[0, 1, 0, 1, 0, 1, 0, 1])?;
        write(&mut file, 0, &h)?;
        file.sync_all()?;
        Self::validate(path, &backing, base, file)
    }

    pub fn open(path: &Path, backing: &Path) -> io::Result<Self> {
        let backing = backing.canonicalize()?;
        let base = Raw::open(&backing, true)?;
        let file = OpenOptions::new().read(true).write(true).open(path)?;
        file.try_lock()?;
        Self::validate(path, &backing, base, file)
    }

    fn validate(path: &Path, backing: &Path, base: Raw, mut file: File) -> io::Result<Self> {
        let size = base.capacity();
        let count = table_size(size)?;
        let len = file.metadata()?.len();
        if len > LIMIT * C {
            return Err(invalid());
        }
        let mut h = vec![0; C as usize];
        read(&mut file, 0, &mut h)?;
        if u32_at(&h, 0) != MAGIC
            || u32_at(&h, 4) != 3
            || u32_at(&h, 20) != 16
            || u64_at(&h, 24) != size
            || u32_at(&h, 32) != 0
            || u32_at(&h, 36) != count as u32
            || u32_at(&h, 56) != 1
            || u32_at(&h, 60) != 0
            || u64_at(&h, 64) != 0
            || u64_at(&h, 72) != 0
            || u64_at(&h, 80) != 0
            || u64_at(&h, 88) != 0
            || u32_at(&h, 96) != 4
        {
            return Err(invalid());
        }
        let offset = u64_at(&h, 8);
        let n = u32_at(&h, 16) as usize;
        let mut i = u32_at(&h, 100) as usize;
        if !matches!(i, 104 | 112)
            || offset > C
            || offset < i as u64
            || n == 0
            || n > 1023
            || offset + n as u64 > C
        {
            return Err(invalid());
        }
        let offset = offset as usize;
        let mut raw = false;
        loop {
            if i + 8 > offset {
                return Err(invalid());
            }
            let tag = u32_at(&h, i);
            let length = u32_at(&h, i + 4) as usize;
            i += 8;
            if length > offset - i {
                return Err(invalid());
            }
            match tag {
                0 if length == 0 => break,
                0xe2792aca if !raw && &h[i..i + length] == b"raw" => raw = true,
                0x6803f857 => (), // descriptive feature table
                _ => return Err(invalid()),
            }
            i += length.next_multiple_of(8);
        }
        let name = std::str::from_utf8(&h[offset..offset + n]).map_err(|_| invalid())?;
        let parent = path.canonicalize()?;
        if !raw || parent.parent().ok_or_else(invalid)?.join(name) != backing {
            return Err(invalid());
        }
        let l1 = u64_at(&h, 40);
        let rt = u64_at(&h, 48);
        let mut used = vec![false; len.div_ceil(C) as usize];
        for addr in [0, l1, rt] {
            claim(&mut used, addr)?;
        }
        read(&mut file, rt, &mut h)?;
        if h[8..].iter().any(|&v| v != 0) {
            return Err(invalid());
        }
        let refs = u64_at(&h, 0);
        claim(&mut used, refs)?;
        let mut tables = vec![0; count];
        let mut map = vec![0; size.div_ceil(C) as usize];
        let mut first = vec![0; count * 8];
        read(&mut file, l1, &mut first)?;
        for (j, table) in tables.iter_mut().enumerate() {
            let entry = u64_at(&first, j * 8);
            if entry == 0 {
                continue;
            }
            if entry & COPIED == 0 {
                return Err(invalid());
            }
            *table = entry & !COPIED;
            claim(&mut used, *table)?;
            read(&mut file, *table, &mut h)?;
            for k in 0..ENTRIES as usize {
                let v = u64_at(&h, 8 * k);
                if v == 0 {
                    continue;
                }
                let slot = map.get_mut(j * ENTRIES as usize + k).ok_or_else(invalid)?;
                if v == 1 {
                    *slot = 1;
                    continue;
                }
                if v & COPIED == 0 {
                    return Err(invalid());
                }
                *slot = v & !COPIED;
                claim(&mut used, *slot)?;
                if *slot + C > len {
                    return Err(invalid());
                }
            }
        }
        read(&mut file, refs, &mut h)?;
        used.resize(LIMIT as usize, false);
        for (pair, &allocated) in h.chunks_exact(2).zip(&used) {
            if pair != [0, u8::from(allocated)] {
                return Err(invalid());
            }
        }
        Ok(Self {
            file,
            base,
            l1,
            refs,
            tables,
            map,
            used,
            failed: false,
        })
    }

    fn allocate(&mut self, data: &[u8], pointer: u64) -> io::Result<u64> {
        let index = self.used.iter().position(|v| !*v).ok_or_else(invalid)?;
        let addr = index as u64 * C;
        write(&mut self.file, addr, data)?;
        write(&mut self.file, self.refs + 2 * index as u64, &[0, 1])?;
        write(&mut self.file, pointer, &(COPIED | addr).to_be_bytes())?;
        self.used[index] = true;
        Ok(addr)
    }

    fn copy_up(&mut self, index: usize) -> io::Result<()> {
        let j = index / ENTRIES as usize;
        let pos = index as u64 * C;
        let mut buf = vec![0; C as usize];
        // Keep the incompatible dirty flag durable until all metadata is safe.
        write(&mut self.file, 72, &1u64.to_be_bytes())?;
        self.file.sync_all()?;
        if self.tables[j] == 0 {
            self.tables[j] = self.allocate(&buf, self.l1 + 8 * j as u64)?;
        }
        if self.map[index] == 0 {
            let n = (self.capacity() - pos).min(C) as usize;
            self.base.read_at(pos, &mut buf[..n])?;
        }
        let pointer = self.tables[j] + 8 * (index as u64 % ENTRIES);
        self.map[index] = self.allocate(&buf, pointer)?;
        self.file.sync_all()?;
        write(&mut self.file, 72, &0u64.to_be_bytes())?;
        self.file.sync_all()
    }
}
impl BlockBackend for Qcow2 {
    fn capacity(&self) -> u64 {
        self.base.capacity()
    }
    fn read_only(&self) -> bool {
        false
    }
    fn read_at(&mut self, mut pos: u64, mut data: &mut [u8]) -> io::Result<()> {
        if self.failed {
            return Err(invalid());
        }
        extent(self.capacity(), pos, data.len())?;
        while !data.is_empty() {
            let n = data.len().min((C - pos % C) as usize);
            let (part, rest) = data.split_at_mut(n);
            match self.map[(pos / C) as usize] {
                0 => self.base.read_at(pos, part)?,
                1 => part.fill(0),
                addr => read(&mut self.file, addr + pos % C, part)?,
            }
            pos += n as u64;
            data = rest;
        }
        Ok(())
    }
    fn write_at(&mut self, mut pos: u64, mut data: &[u8]) -> io::Result<()> {
        if self.failed {
            return Err(invalid());
        }
        extent(self.capacity(), pos, data.len())?;
        while !data.is_empty() {
            let n = data.len().min((C - pos % C) as usize);
            let i = (pos / C) as usize;
            if self.map[i] <= 1 {
                self.failed = true;
                self.copy_up(i)?;
                self.failed = false;
            }
            write(&mut self.file, self.map[i] + pos % C, &data[..n])?;
            data = &data[n..];
            pos += n as u64;
        }
        Ok(())
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.failed {
            return Err(invalid());
        }
        self.file.sync_all()
    }
}
