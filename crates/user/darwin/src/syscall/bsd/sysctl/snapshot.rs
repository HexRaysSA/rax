//! A macOS kernel's sysctl nodes as `tools/user/darwin/sysctl_dump.c -v`
//! recorded them, for a host that is not macOS: the guest root the user
//! space comes from also names the kernel that space expects.
//!
//! One node per line, tab-separated: name, OID (comma-separated), kind
//! (hexadecimal), format, description, and the value in hexadecimal (`-` for
//! an interior node, or a value the kernel refused). `\t`, `\n`, and `\\`
//! escape those characters. The kernel does not describe a node whose handler
//! takes more OID components (`kern.proc.pid`): its kind and format are `-`,
//! and it has no value here. The values do not change while the guest runs.

use std::io;
use std::path::Path;
use std::sync::OnceLock;

use super::host::Reply;
use super::tree::{CTLTYPE, CTLTYPE_NODE};
use crate::abi::Errno;

/// The recording's path in the guest root.
pub const PATH: &str = ".rax/sysctl.tsv";

/// `CTLTYPE_QUAD`.
const CTLTYPE_QUAD: u32 = 4;

struct Node {
    oid: Vec<i32>,
    name: String,
    /// `None` for a node whose handler takes more OID components.
    kind: Option<u32>,
    fmt: String,
    descr: String,
    value: Option<Vec<u8>>,
}

impl Node {
    fn has_type(&self, wanted: u32) -> bool {
        self.kind.is_some_and(|kind| kind & CTLTYPE == wanted)
    }

    fn is_interior(&self) -> bool {
        self.has_type(CTLTYPE_NODE)
    }
}

/// The recorded nodes, sorted by OID.
pub struct Snapshot(Vec<Node>);

static LOADED: OnceLock<Snapshot> = OnceLock::new();

/// The recording this process uses, if its guest root has one.
pub fn loaded() -> Option<&'static Snapshot> {
    LOADED.get()
}

/// Reads the recording in guest root `root`; a root without one is valid.
/// An emulator process has one root, so the first recording stays.
pub fn load(root: &Path) -> io::Result<()> {
    if LOADED.get().is_some() {
        return Ok(());
    }
    let text = match std::fs::read_to_string(root.join(PATH)) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let snapshot = Snapshot::parse(&text).map_err(|line| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("malformed sysctl node on line {line}"),
        )
    })?;
    let _ = LOADED.set(snapshot);
    Ok(())
}

fn unescape(field: &str) -> String {
    let mut out = String::with_capacity(field.len());
    let mut chars = field.chars();
    while let Some(c) = chars.next() {
        out.push(match c {
            '\\' => match chars.next() {
                Some('t') => '\t',
                Some('n') => '\n',
                Some(other) => other,
                None => '\\',
            },
            c => c,
        });
    }
    out
}

fn hex(field: &str) -> Option<Vec<u8>> {
    if !field.is_ascii() || !field.len().is_multiple_of(2) {
        return None;
    }
    (0..field.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&field[i..i + 2], 16).ok())
        .collect()
}

fn node(line: &str) -> Option<Node> {
    let mut fields = line.split('\t');
    let name = unescape(fields.next()?);
    let oid = fields
        .next()?
        .split(',')
        .map(|part| part.parse().ok())
        .collect::<Option<Vec<i32>>>()?;
    let kind = match fields.next()? {
        "-" => None,
        kind => Some(u32::from_str_radix(kind.strip_prefix("0x")?, 16).ok()?),
    };
    let fmt = unescape(fields.next()?);
    let descr = unescape(fields.next()?);
    let value = match fields.next()? {
        "-" => None,
        value => Some(hex(value)?),
    };
    fields.next().is_none().then_some(Node {
        oid,
        name,
        kind,
        fmt,
        descr,
        value,
    })
}

fn oid_bytes(oid: &[i32]) -> Vec<u8> {
    oid.iter().flat_map(|part| part.to_le_bytes()).collect()
}

fn c_string(text: &str) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

impl Snapshot {
    /// The nodes in `text`, or the number of the first malformed line.
    fn parse(text: &str) -> Result<Self, usize> {
        let mut nodes = text
            .lines()
            .enumerate()
            .map(|(index, line)| node(line).ok_or(index + 1))
            .collect::<Result<Vec<Node>, usize>>()?;
        nodes.sort_by(|a, b| a.oid.cmp(&b.oid));
        Ok(Self(nodes))
    }

    fn find(&self, oid: &[i32]) -> Result<&Node, Errno> {
        self.0
            .binary_search_by(|node| node.oid.as_slice().cmp(oid))
            .map(|index| &self.0[index])
            .map_err(|_| Errno::ENOENT)
    }

    /// The bytes the node `oid` copies out, the metadata nodes included, into
    /// a buffer of `room` bytes (`None`: a size query).
    fn value(&self, oid: &[i32], room: Option<u64>, new: Option<&[u8]>) -> Result<Vec<u8>, Errno> {
        match oid {
            [0, 1, args @ ..] => Ok(c_string(&self.find(args)?.name)),
            [0, 2, args @ ..] => self
                .0
                .iter()
                .find(|node| node.oid.as_slice() > args && !node.is_interior())
                .map(|node| oid_bytes(&node.oid))
                .ok_or(Errno::ENOENT),
            [0, 3] => {
                let name = new.ok_or(Errno::ENOENT)?;
                let name = name.strip_suffix(b".").unwrap_or(name);
                self.0
                    .iter()
                    .find(|node| node.name.as_bytes() == name)
                    .map(|node| oid_bytes(&node.oid))
                    .ok_or(Errno::ENOENT)
            }
            [0, 4, args @ ..] => {
                let node = self.find(args)?;
                let mut out = node.kind.ok_or(Errno::ENOENT)?.to_le_bytes().to_vec();
                out.extend(c_string(&node.fmt));
                Ok(out)
            }
            [0, 5, args @ ..] => Ok(c_string(&self.find(args)?.descr)),
            _ => {
                let node = self.find(oid)?;
                if node.is_interior() {
                    return Err(Errno::EISDIR);
                }
                let refused = node.kind.map_or(Errno::ENOENT, |_| Errno::EPERM);
                let value = node.value.clone().ok_or(refused)?;
                // sysctl_io_number: a 32-bit buffer takes a 64-bit number
                // that fits.
                if node.has_type(CTLTYPE_QUAD)
                    && room == Some(4)
                    && let Ok(wide) = <[u8; 8]>::try_from(value.as_slice())
                {
                    return i32::try_from(i64::from_le_bytes(wide))
                        .map(|narrow| narrow.to_le_bytes().to_vec())
                        .map_err(|_| Errno::ERANGE);
                }
                Ok(value)
            }
        }
    }

    /// `sysctl` as the recorded kernel would answer it.
    pub fn sysctl(&self, oid: &[i32], room: Option<u64>, new: Option<&[u8]>) -> Reply {
        let failed = |error| Reply {
            result: Err(error),
            data: Vec::new(),
            len: 0,
        };
        match self.value(oid, room, new) {
            Err(error) => failed(error),
            // sysctl_old_user copies nothing of a value that does not fit.
            Ok(value) if room.is_some_and(|room| room < value.len() as u64) => {
                failed(Errno::ENOMEM)
            }
            Ok(value) => Reply {
                result: Ok(()),
                len: value.len() as u64,
                data: if room.is_some() { value } else { Vec::new() },
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "kern\t1\t0xc0e00001\tN\thigh\\tkernel\t-\n\
        kern.osversion\t1,65\t0xc1e00003\tA\t\t32364100\n\
        kern.ostype\t1,1\t0x81e00003\tA\t\t44617277696e00\n\
        kern.wide\t1,70\t0x80e00004\tQ\t\t0700000000000000\n\
        kern.huge\t1,71\t0x80e00004\tQ\t\t0000000001000000\n\
        kern.secret\t1,72\t0x80e00002\tI\t\t-\n";

    fn read(snapshot: &Snapshot, oid: &[i32]) -> Result<Vec<u8>, Errno> {
        let reply = snapshot.sysctl(oid, Some(64), None);
        reply.result.map(|()| reply.data)
    }

    #[test]
    fn values_follow_the_copy_out_rules() {
        let s = Snapshot::parse(TEXT).unwrap();
        assert_eq!(read(&s, &[1, 65]), Ok(b"26A\0".to_vec()));
        assert_eq!(read(&s, &[1]), Err(Errno::EISDIR));
        assert_eq!(read(&s, &[1, 72]), Err(Errno::EPERM));
        assert_eq!(read(&s, &[1, 99]), Err(Errno::ENOENT));
        let size = s.sysctl(&[1, 65], None, None);
        assert_eq!((size.result, size.data.len(), size.len), (Ok(()), 0, 4));
        let short = s.sysctl(&[1, 65], Some(3), None);
        assert_eq!((short.result, short.len), (Err(Errno::ENOMEM), 0));
        assert_eq!(s.sysctl(&[1, 70], Some(4), None).data, 7i32.to_le_bytes());
        assert_eq!(read(&s, &[1, 70]), Ok(7i64.to_le_bytes().to_vec()));
        let narrow = s.sysctl(&[1, 71], Some(4), None);
        assert_eq!(narrow.result, Err(Errno::ERANGE));
    }

    #[test]
    fn metadata_describes_the_nodes() {
        let s = Snapshot::parse(TEXT).unwrap();
        assert_eq!(read(&s, &[0, 1, 1, 65]), Ok(b"kern.osversion\0".to_vec()));
        // The walk visits leaves in OID order.
        assert_eq!(read(&s, &[0, 2, 1]), Ok(oid_bytes(&[1, 1])));
        assert_eq!(read(&s, &[0, 2, 1, 1]), Ok(oid_bytes(&[1, 65])));
        assert_eq!(read(&s, &[0, 2, 1, 72]), Err(Errno::ENOENT));
        let name = s.sysctl(&[0, 3], Some(48), Some(b"kern.ostype"));
        assert_eq!(name.data, oid_bytes(&[1, 1]));
        assert_eq!(read(&s, &[0, 4, 1, 1]), Ok(b"\x03\0\xe0\x81A\0".to_vec()));
        assert_eq!(read(&s, &[0, 5, 1]), Ok(b"high\tkernel\0".to_vec()));
    }

    #[test]
    fn a_node_with_a_handler_for_more_components_has_only_a_name() {
        let s = Snapshot::parse("kern.proc.pid\t1,14,1\t-\t-\t\t-\n").unwrap();
        assert_eq!(read(&s, &[0, 1, 1, 14, 1]), Ok(b"kern.proc.pid\0".to_vec()));
        assert_eq!(read(&s, &[0, 2, 1]), Ok(oid_bytes(&[1, 14, 1])));
        for oid in [&[0, 4, 1, 14, 1][..], &[1, 14, 1], &[1, 14, 1, 42]] {
            assert_eq!(read(&s, oid), Err(Errno::ENOENT), "{oid:?}");
        }
    }

    #[test]
    fn malformed_recordings_name_their_line() {
        for (text, line) in [
            ("kern\t1\t0x1\tN\t", 1),
            ("kern\t1\t0x1\tN\t\t-\nkern.a\t1,x\t0x2\tI\t\t00", 2),
            ("kern.a\t1,2\t0x2\tI\t\t0", 1),
            ("kern.a\t1,2\t0x2\tI\t\t00\textra", 1),
        ] {
            assert_eq!(Snapshot::parse(text).err(), Some(line), "{text:?}");
        }
    }
}
