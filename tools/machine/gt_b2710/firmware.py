"""Inspect Samsung B2710 download sets without treating packaged AMSS as RAM."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

BLOCK = 0x20000
TRAILER = 1024


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def field(data, offset, length):
    return data[offset:offset + length].split(b"\0", 1)[0].decode("ascii")


def partitions(image):
    require(len(image) == 8192, "wrong MIBIB payload size")
    require(struct.unpack_from("<III", image) == (0xfe569fac, 0xcd7f127a, 4), "MIBIB header")
    magic, magic2, version, count = struct.unpack_from("<4I", image, 2048)
    require((magic, magic2, version) == (0x55ee73aa, 0xe35ebddb, 3), "system partition header")
    require(0 < count <= (2048 - 16) // 28, "invalid partition count")
    result = {}
    end = 0
    for i in range(count):
        off = 2064 + 28 * i
        name = field(image, off, 16)
        start, length, flags = struct.unpack_from("<III", image, off + 16)
        require(name and name not in result and start >= end and length, "overlapping partitions")
        require(length != 0xffffffff or i == count - 1, "unbounded intermediate partition")
        end = start + length
        result[name] = dict(offset=start * BLOCK, attributes=flags,
                            size=None if length == 0xffffffff else length * BLOCK)
    return result


def inspect(root, variant="Mid"):
    records = {}
    maps = []
    selected = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {
                ".mbn", ".bin", ".rc1", ".rc2", ".ffs", ".app", ".csc"}:
            continue
        data = path.read_bytes()
        tail = data[-TRAILER:]
        require(len(data) > TRAILER and tail[:4] == b"\xcd\xab\xcd\xab", f"{path}: trailer")
        require(field(tail, 12, 32) == "B2710", f"{path}: product")
        kind = field(tail, 44, 12)
        require(path.suffix.lower() == "." + kind, f"{path}: type")
        require(struct.unpack_from("<II", tail, 64) == (2048, BLOCK), f"{path}: geometry")
        offset = struct.unpack_from("<I", tail, 4)[0]
        name = path.relative_to(root).as_posix()
        length = len(data) - TRAILER
        record = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                      payload_bytes=length, download_address=offset, type=kind)
        records[name] = record
        if path.name.startswith("mibib"):
            maps.append(partitions(data[:-TRAILER]))
        if path.name == "amss_compressed.bin":
            require(struct.unpack_from("<I", tail, 0x194)[0] == length, "AMSS size mismatch")
            record.update(build=field(tail, 0x1e8, 64), tool=field(tail, 0x228, 32),
                          elf_offset=data.find(b"\x7fELF", 0, length),
                          qmd_offset=data.find(b"QMD\0", 0, length))
        if path.name == "osbl.mbn":
            dest, size = struct.unpack_from("<II", data, 12)
            require(size + 40 == length, "OSBL MBN size")
            record.update(load=dest, code_bytes=size)
        # DBL and MIBIB2 both specify zero. CSC and APP are downloader
        # selectors. Do not silently overwrite DBL or invent an FTL mapping.
        if kind in {"app", "csc"} or path.name == "mibib2.mbn":
            continue
        if kind == "rc2" and f"({variant})" not in name:
            continue
        selected.append((offset, offset + length, name))
    require(len(maps) == 2 and maps[0] == maps[1], "MIBIB copies disagree")
    for filename, part in [("BOOTFILES/fsbl.mbn", "0:FSBL"), ("BOOTFILES/osbl.mbn", "0:OSBL"),
                           ("amss_compressed.bin", "0:AMSS")]:
        item = records[filename]
        region = maps[0][part]
        require(item["download_address"] == region["offset"] and
                item["payload_bytes"] <= region["size"], f"{part}: MIBIB placement")
    selected.sort()
    for before, after in zip(selected, selected[1:]):
        require(before[1] <= after[0], f"overlap: {before[2]}, {after[2]}")
    return dict(product="GT-B2710", ram_bytes=128 << 20, page_bytes=2048, block_bytes=BLOCK,
                partitions=maps[0], components=records, staged_extents=selected,
                missing_factoryfs=not any(r["type"] == "ffs" for r in records.values()),
                handoff=None, interactive_ui_verified=False)


def stage(root, report, destination, size, installed=None, pages=None):
    """Keep the original main-area offsets and append the optional spare plane."""
    require(size >= report["partitions"]["0:EFS2"]["offset"] and
            size >= report["staged_extents"][-1][1], "flash too small")
    with destination.open("xb") as out:
        erased = b"\xff" * BLOCK
        length = size + (size // 32 if pages else 0)
        for _ in range(length // BLOCK):
            out.write(erased)
        for start, end, name in report["staged_extents"]:
            data = (root / name).read_bytes()
            require(hashlib.sha256(data).hexdigest() == report["components"][name]["sha256"],
                    f"{name} changed during staging")
            out.seek(start)
            if installed is not None and name == "amss_compressed.bin":
                require(len(installed) == end-start, "installed AMSS size changed")
                out.write(installed)
            else:
                out.write(data[:end-start])
        for index, (data, spare) in (pages or {}).items():
            require(report["staged_extents"][-1][1] <= index * 2048 < size,
                    "XSR metadata overlaps staged payload or exceeds flash")
            out.seek(index * 2048)
            out.write(data)
            out.seek(size + index * 64)
            out.write(spare)


def prepare(root, report, output, size):
    from osbl import download, load_image
    from volume import format_volume
    pages = format_volume(root) if size == 256 << 20 else {}
    installed = download(root)
    ram, manifest, segments = load_image(root, installed)
    output.mkdir(mode=0o700)
    stage(root, report, output / "factory.raw", size, installed, pages)
    with (output / manifest["image"]).open("xb") as file:
        file.write(ram)
    report.update(handoff=manifest, segments=segments, flash_bytes=size,
                  spare_bytes=size // 32 if pages else 0, xsr_pages=sorted(pages),
                  installed_sha256=hashlib.sha256(installed).hexdigest())
    for name, value in [("inventory.json", report), ("handoff.json", manifest)]:
        with (output / name).open("x") as file:
            json.dump(value, file, indent=2, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rc2", choices=["Mid", "Low"], default="Mid")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stage", type=Path, help="new diagnostic raw image without OSBL conversion")
    action.add_argument("--prepare", type=Path, help="new private directory for RAM, flash and manifest")
    parser.add_argument("--flash-mib", choices=[128, 256], type=int)
    args = parser.parse_args()
    report = inspect(args.directory, args.rc2)
    if args.prepare:
        prepare(args.directory, report, args.prepare, (args.flash_mib or 256) << 20)
    if args.stage:
        if not args.flash_mib:
            parser.error("--stage requires explicit --flash-mib")
        stage(args.directory, report, args.stage, args.flash_mib << 20)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
