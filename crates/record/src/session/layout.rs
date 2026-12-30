//! What an address space contains, and how that differs from what a lane has
//! reported about it.

use crate::image::Image;
use crate::system::{Access, Mapping, Module, SystemEvent};
use std::collections::BTreeMap;
use std::sync::Arc;

/// The part of a file that is mapped at the start of a [`Region`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Source {
    /// Tells files apart while they are mapped.
    pub file: [u64; 2],
    pub offset: u64,
}

/// Where an image is loaded.
#[derive(Clone, Debug)]
pub struct Loaded {
    /// Address of its first byte.
    pub base: u64,
    pub image: Arc<Image>,
    pub path: Arc<str>,
}

impl Loaded {
    fn is(&self, other: &Self) -> bool {
        self.base == other.base
            && self.path == other.path
            && (Arc::ptr_eq(&self.image, &other.image) || self.image == other.image)
    }
}

/// Mapped memory with the same properties.
#[derive(Clone, Debug, Default)]
pub struct Region {
    pub start: u64,
    /// Address after the last byte.
    pub end: u64,
    pub access: Access,
    /// Path of the mapped file, or the purpose of the memory.
    pub name: Option<Arc<str>>,
    pub source: Option<Source>,
    /// The image to which this memory belongs. It is sufficient if one region
    /// of an image names it.
    pub image: Option<Loaded>,
}

impl Region {
    /// Whether `next` continues this region at another address.
    fn has_kind_of(&self, next: &Self) -> bool {
        let shift = |region: &Self| {
            let source = region.source?;
            Some((source.file, region.start.wrapping_sub(source.offset)))
        };
        self.name == next.name && shift(self) == shift(next)
    }
}

#[derive(Debug)]
struct Entry {
    loaded: Loaded,
    /// The file, if a region of it is mapped.
    file: Option<[u64; 2]>,
    /// Modules that were loaded earlier have a lower number here.
    order: u64,
    /// The number under which the lane has reported the module.
    number: Option<u64>,
}

/// An address space as a lane sees it.
#[derive(Debug, Default)]
pub(super) struct Layout {
    version: Option<u64>,
    /// Regions in ascending order.
    now: Vec<Region>,
    /// The regions that have been reported.
    told: Vec<Region>,
    /// Modules by the address of the first byte.
    modules: BTreeMap<u64, Entry>,
    /// Number of modules that have been loaded so far.
    loads: u64,
    /// Reported modules that are not loaded any more.
    gone: Vec<u64>,
}

/// How a name selects the module to which offsets refer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Match {
    None,
    /// The module begins at this address.
    One(u64),
    /// Several modules have the name. The one that was loaded first begins at
    /// this address.
    Several(u64),
}

impl Layout {
    pub fn version(&self) -> Option<u64> {
        self.version
    }

    /// Takes over the state `version` of the address space. The regions are in
    /// ascending order.
    pub fn update(&mut self, version: u64, regions: Vec<Region>) {
        self.version = Some(version);
        let mut modules: BTreeMap<u64, Entry> = BTreeMap::new();
        for region in &regions {
            if let Some(loaded) = &region.image {
                modules.entry(loaded.base).or_insert_with(|| {
                    self.loads += 1;
                    Entry {
                        loaded: loaded.clone(),
                        file: region.source.map(|source| source.file),
                        order: self.loads,
                        number: None,
                    }
                });
            }
        }
        for (base, old) in std::mem::take(&mut self.modules) {
            match modules.get_mut(&base) {
                Some(new) if new.loaded.is(&old.loaded) => {
                    (new.order, new.number) = (old.order, old.number);
                }
                // Code can lose the permission to run for a while.
                None if is_mapped(&regions, &old) => {
                    modules.insert(base, old);
                }
                _ => self.gone.extend(old.number),
            }
        }
        self.modules = modules;
        self.now = regions;
    }

    /// The module with this name. A path selects only the file itself.
    pub fn find(&self, name: &str) -> Match {
        let is_separator = |byte| matches!(byte, '/' | '\\');
        let is_path = name.contains(is_separator);
        let has_name = |path: &str| {
            let last = path.rsplit(is_separator).next().unwrap_or(path);
            let given = if is_path { path } else { last };
            // Windows does not distinguish upper and lower case.
            match path.contains('\\') {
                true => given.eq_ignore_ascii_case(name),
                false => given == name,
            }
        };
        let modules = self.modules.values();
        let found = modules.filter(|entry| has_name(&entry.loaded.path));
        // Another module with the same name must not replace the first one.
        match (found.clone().min_by_key(|entry| entry.order), found.count()) {
            (None, _) => Match::None,
            (Some(first), 1) => Match::One(first.loaded.base),
            (Some(first), _) => Match::Several(first.loaded.base),
        }
    }

    /// Reports everything that has changed since the last report. `next` is the
    /// number for the next module, and `program` the first address of the
    /// program that the process runs.
    pub fn report(
        &mut self,
        next: &mut u64,
        program: Option<u64>,
        mut tell: impl FnMut(SystemEvent),
    ) {
        for module in self.gone.drain(..) {
            tell(SystemEvent::Unloaded { module });
        }
        for (base, entry) in &mut self.modules {
            if entry.number.is_some() {
                continue;
            }
            let (number, image) = (*next, &entry.loaded.image);
            *next += 1;
            entry.number = Some(number);
            tell(SystemEvent::Loaded(Module {
                number,
                base: *base,
                size: image.size,
                preferred: image.preferred,
                is_program: program == Some(*base),
                format: image.format,
                identity: image.identity.clone(),
                digest: image.digest,
                path: entry.loaded.path.as_ref().into(),
            }));
        }
        compare(&self.told, &self.now, &mut tell);
        self.told.clone_from(&self.now);
    }
}

/// Whether a part of the file is still where the module is.
fn is_mapped(regions: &[Region], module: &Entry) -> bool {
    let first = module.loaded.base;
    let end = first.saturating_add(module.loaded.image.size);
    let index = regions.partition_point(|region| region.end <= first);
    let regions = regions[index..].iter();
    let mut regions = regions.take_while(|region| region.start < end);
    module.file.is_some()
        && regions.any(|region| region.source.map(|source| source.file) == module.file)
}

/// What happened to a part of the address space.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Change {
    Unmapped,
    /// To the region with this index.
    Mapped(usize),
    Protected(usize),
}

/// Reports how `new` differs from `old`. How memory is divided into regions
/// makes no difference.
fn compare(old: &[Region], new: &[Region], tell: &mut impl FnMut(SystemEvent)) {
    let mut tell = |(start, end, change): (u64, u64, Change)| {
        let (address, length) = (start, end - start);
        tell(match change {
            Change::Unmapped => SystemEvent::Unmapped { address, length },
            Change::Protected(index) => SystemEvent::Protected {
                address,
                length,
                access: new[index].access,
            },
            Change::Mapped(index) => {
                let region = &new[index];
                let offset = region.source.map(|source| source.offset);
                SystemEvent::Mapped(Mapping {
                    address,
                    length,
                    access: region.access,
                    offset: offset.map(|offset| offset.wrapping_add(start - region.start)),
                    name: region.name.as_deref().unwrap_or_default().into(),
                })
            }
        });
    };
    let mut pending: Option<(u64, u64, Change)> = None;
    let (mut left, mut right, mut at) = (0, 0, 0);
    loop {
        while old.get(left).is_some_and(|region| region.end <= at) {
            left += 1;
        }
        while new.get(right).is_some_and(|region| region.end <= at) {
            right += 1;
        }
        let (before, after) = (old.get(left), new.get(right));
        // The regions do not change before this address.
        let edge = |region: Option<&Region>| {
            region.map(|region| match region.start > at {
                true => region.start,
                false => region.end,
            })
        };
        let Some(end) = edge(before).into_iter().chain(edge(after)).min() else {
            break;
        };
        let before = before.filter(|region| region.start <= at);
        let change = match (before, after.filter(|region| region.start <= at)) {
            (None, None) => None,
            (Some(_), None) => Some(Change::Unmapped),
            (Some(before), Some(after)) if before.has_kind_of(after) => {
                (before.access != after.access).then_some(Change::Protected(right))
            }
            (_, Some(_)) => Some(Change::Mapped(right)),
        };
        match (&mut pending, change) {
            (Some((_, last, previous)), Some(change)) if *last == at && *previous == change => {
                *last = end;
            }
            (_, Some(change)) => {
                if let Some(done) = pending.replace((at, end, change)) {
                    tell(done);
                }
            }
            (_, None) => {}
        }
        at = end;
    }
    if let Some(done) = pending {
        tell(done);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;

    fn image(base: u64, identity: u8, path: &str) -> Loaded {
        Loaded {
            base,
            image: Arc::new(Image {
                identity: vec![identity],
                size: 0x100,
                ..Image::default()
            }),
            path: path.into(),
        }
    }

    /// Anonymous memory without a name, or a file whose name is its number.
    fn region(start: u64, end: u64, access: u8, file: u64) -> Region {
        let source = (file != 0).then_some(Source {
            file: [file, 0],
            offset: start - (start & !0xff),
        });
        Region {
            start,
            end,
            access: Access(access),
            name: source.map(|_| file.to_string().into()),
            source,
            image: None,
        }
    }

    #[derive(Default)]
    struct Test {
        layout: Layout,
        next: u64,
    }

    impl Test {
        fn update(&mut self, regions: impl Into<Vec<Region>>) {
            let version = self.layout.version.map_or(0, |version| version + 1);
            self.layout.update(version, regions.into());
        }

        fn report(&mut self) -> String {
            let mut text = String::new();
            self.layout.report(&mut self.next, Some(0x100), |event| {
                let result = match event {
                    SystemEvent::Loaded(module) => {
                        let mark = if module.is_program { "*" } else { "" };
                        let (number, base) = (module.number, module.base);
                        write!(text, " +{number}{mark}@{base:x}:{}", module.identity[0])
                    }
                    SystemEvent::Unloaded { module } => write!(text, " -{module}"),
                    SystemEvent::Mapped(mapping) => {
                        let (from, length) = (mapping.address, mapping.length);
                        write!(text, " {from:x}+{length:x}={}", mapping.access.0).unwrap();
                        match mapping.offset {
                            Some(offset) => write!(text, ",{}:{offset:x}", mapping.name),
                            None => Ok(()),
                        }
                    }
                    SystemEvent::Unmapped { address, length } => {
                        write!(text, " {address:x}+{length:x}!")
                    }
                    SystemEvent::Protected {
                        address,
                        length,
                        access,
                    } => write!(text, " {address:x}+{length:x}~{}", access.0),
                    event => panic!("{event:?}"),
                };
                result.unwrap();
            });
            text.trim_start().into()
        }

        fn check(&mut self, regions: impl Into<Vec<Region>>, expected: &str) {
            self.update(regions);
            assert_eq!(self.report(), expected);
        }
    }

    #[test]
    fn only_changes_are_reported() {
        let mut test = Test::default();
        let first = [region(0x10, 0x20, 3, 0), region(0x40, 0x80, 1, 7)];
        test.check(first.clone(), "10+10=3 40+40=1,7:40");
        test.check(first, "");
        // One region has become two, and the memory between them is new.
        let split = [
            region(0x10, 0x18, 3, 0),
            region(0x18, 0x40, 3, 0),
            region(0x40, 0x60, 1, 7),
            region(0x60, 0x80, 5, 7),
        ];
        test.check(split, "20+20=3 60+20~5");
        // Another file is at the same place.
        test.check([region(0x50, 0x70, 5, 8)], "10+40! 50+20=5,8:50 70+10!");
        test.check([], "50+20!");
    }

    #[test]
    fn another_part_of_a_file_is_another_mapping() {
        let mut test = Test::default();
        test.check([region(0x10, 0x20, 1, 7)], "10+10=1,7:10");
        let mut moved = region(0x10, 0x20, 1, 7);
        moved.source.as_mut().unwrap().offset = 0x30;
        test.check([moved], "10+10=1,7:30");
    }

    #[test]
    fn changes_before_a_report_are_summarized() {
        let mut test = Test::default();
        test.update([region(0x10, 0x20, 1, 0)]);
        test.update([region(0x10, 0x20, 2, 0), region(0x30, 0x40, 1, 0)]);
        test.update([region(0x10, 0x20, 4, 0)]);
        assert_eq!(test.report(), "10+10=4");
    }

    #[test]
    fn a_module_lives_as_long_as_its_file_is_mapped() {
        let mut test = Test::default();
        let code = |access, base| Region {
            image: Some(image(base, 1, "/a/x.so")),
            ..region(base + 0x20, base + 0x40, access, 7)
        };
        let data = region(0x100, 0x120, 1, 7);
        test.check(
            [data.clone(), code(5, 0x100)],
            "+0*@100:1 100+20=1,7:0 120+20=5,7:20",
        );
        // Code that is written does not run meanwhile.
        test.check([data, region(0x120, 0x140, 3, 7)], "120+20~3");
        // The same image at another place is another module.
        test.check([code(5, 0x300)], "-0 +1@300:1 100+40! 320+20=5,7:20");
        // Only another file is there.
        test.check([region(0x320, 0x340, 5, 8)], "-1 320+20=5,8:20");
    }

    #[test]
    fn another_image_replaces_a_module() {
        let mut test = Test::default();
        let at = |identity| Region {
            image: Some(image(0x100, identity, "/x")),
            ..region(0x120, 0x140, 5, 7)
        };
        test.check([at(1)], "+0*@100:1 120+20=5,7:20");
        test.check([at(2)], "-0 +1*@100:2");
        // It was not reported, so it does not have to be withdrawn.
        test.update([at(3)]);
        test.check([], "-1 120+20!");
    }

    #[test]
    fn a_name_selects_a_module() {
        let mut test = Test::default();
        let at = |base, path| Region {
            image: Some(image(base, 1, path)),
            ..region(base, base + 0x10, 5, base)
        };
        let find = |test: &Test, name| test.layout.find(name);
        assert_eq!(find(&test, "x"), Match::None);
        test.update([at(0x500, "/lib/x.so"), at(0x900, r"C:\Dir\App.exe")]);
        assert_eq!(find(&test, "x.so"), Match::One(0x500));
        assert_eq!(find(&test, "/lib/x.so"), Match::One(0x500));
        assert_eq!(find(&test, "app.EXE"), Match::One(0x900));
        assert_eq!(find(&test, r"c:\dir\app.exe"), Match::One(0x900));
        for name in ["X.so", "lib/x.so", "so", ""] {
            assert_eq!(find(&test, name), Match::None, "{name}");
        }
        // The first one remains selected.
        test.update([at(0x100, "/other/x.so"), at(0x500, "/lib/x.so")]);
        assert_eq!(find(&test, "x.so"), Match::Several(0x500));
        assert_eq!(find(&test, "/other/x.so"), Match::One(0x100));
    }
}
