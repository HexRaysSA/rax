#!/bin/sh
# Makes the guest root that rax-user needs to run macOS arm64 programs on a
# host other than macOS, from a Mac that ssh reaches:
#
#   tools/user/darwin/make_sysroot.sh user@mac DIR
#   rax-user --sysroot DIR ./program
#
# DIR receives dyld, the arm64e shared cache (about 7 GB, which holds the
# system libraries), the version of macOS, and .rax/sysctl.tsv: the kernel's
# sysctl nodes as sysctl_dump.c records them. The recording contains the Mac's
# host name and boot identifiers. These files are Apple's: do not distribute
# them. The Mac needs the Command Line Tools for the recording; nothing stays
# on it.
set -eu

if [ $# -ne 2 ]; then
    echo "usage: $0 user@mac DIR" >&2
    exit 2
fi
mac=$1
root=$2
here=$(cd "$(dirname "$0")" && pwd)
cache=System/Cryptexes/OS/System/Library/dyld

mkdir -p "$root/usr/lib" "$root/$cache" "$root/System/Library/CoreServices" "$root/.rax"
rsync -t "$mac:/usr/lib/dyld" "$root/usr/lib/dyld"
rsync -t "$mac:/System/Library/CoreServices/SystemVersion.plist" \
    "$root/System/Library/CoreServices/SystemVersion.plist"
rsync -rt --partial --include='dyld_shared_cache_arm64e*' --exclude='*' \
    "$mac:/$cache/" "$root/$cache/"

# The network statistics (net) are of no use to a guest.
ssh "$mac" 'set -e
    dir=$(mktemp -d /tmp/rax-sysroot.XXXXXX)
    trap "rm -r \"$dir\"" EXIT
    cat > "$dir/sysctl_dump.c"
    xcrun clang -O1 -o "$dir/sysctl_dump" "$dir/sysctl_dump.c"
    "$dir/sysctl_dump" -v sysctl user kern vm vfs debug security' \
    < "$here/sysctl_dump.c" > "$root/.rax/sysctl.tsv.new"
mv "$root/.rax/sysctl.tsv.new" "$root/.rax/sysctl.tsv"
echo "$root: $(wc -l < "$root/.rax/sysctl.tsv") sysctl nodes, $(du -sh "$root" | cut -f1)"
