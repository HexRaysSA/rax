#!/bin/sh
set -eu

if [ "$#" -lt 5 ]; then
    printf 'Usage: %s SYSTEM_ROOT TITLE_EXE GDK_RUNTIME GDK_GRAPHICS_DIR VENDOR_DLL_DIR [RAX_OPTIONS...]\n' "$0" >&2
    exit 2
fi

absolute() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *) printf '%s/%s\n' "$(pwd -P)" "$1" ;;
    esac
}

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd -P)
rax_user=${RAX_USER:-"$repo/target/release/rax-user"}
case "$rax_user" in
    */*) rax_user=$(absolute "$rax_user") ;;
esac
if ! command -v "$rax_user" >/dev/null 2>&1; then
    printf 'Cannot execute rax-user at %s\n' "$rax_user" >&2
    exit 127
fi
system_root=$(absolute "$1")
title_exe=$(absolute "$2")
runtime=$(absolute "$3")
graphics=$(absolute "$4")
vendor=$(absolute "$5")
shift 5

for file in "$title_exe" "$runtime" "$graphics/d3d12_xs.dll" \
    "$graphics/xgs12_pc_xs.dll" "$vendor/gameinput.dll" "$vendor/xg_xs.dll"; do
    if [ ! -f "$file" ]; then
        printf 'Missing launch input: %s\n' "$file" >&2
        exit 2
    fi
done
if [ ! -d "$system_root/Windows/System32" ] || [ -L "$system_root/Windows" ] ||
    [ -L "$system_root/Windows/System32" ]; then
    printf 'Expected a physical GameOS Windows/System32 directory under %s\n' "$system_root" >&2
    exit 2
fi

temp_root=$(absolute "${TMPDIR:-/tmp}")
work=$(mktemp -d "$temp_root/rax-gameos.XXXXXXXX")
trap 'rm -rf -- "$work"' 0
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$work/system" "$work/startup"
cp -R "$system_root/." "$work/system/"
system32="$work/system/Windows/System32"
# LoadLibraryExW with LOAD_LIBRARY_SEARCH_SYSTEM32 must see the selected GDK runtime.
rm -f -- "$system32/xgameruntime.dll"
cp "$runtime" "$system32/xgameruntime.dll"
ln -s "$vendor/gameinput.dll" "$work/startup/GameInput.dll"
ln -s "$graphics/d3d12_xs.dll" "$work/startup/d3d12_xs.dll"
ln -s "$graphics/xgs12_pc_xs.dll" "$work/startup/xgs12_pc_xs.dll"
ln -s "$vendor/xg_xs.dll" "$work/startup/xg_xs.dll"

cd -- "$(dirname -- "$title_exe")"
"$rax_user" --os windows --windows-gameos --windows-gameos-analysis \
    --drive "C=$work/system" --drive "D=$(pwd -P)" --cwd "D:\\" \
    --dll-path "$work/startup" --dll-path "$system32" \
    "$@" --dll-path "$vendor" "$(basename -- "$title_exe")"
