#!/usr/bin/env bash
# Build the independent HVX and monitor oracles outside the source tree.
set -euo pipefail

out=${1:?usage: build_qcom.sh OUTPUT_DIRECTORY [qualcomm|upstream]}
flavor=${2:-qualcomm}
mkdir -p "$out"
cd "$out"
root=$PWD
mkdir -p downloads

unpack() {
    local project=$1 revision=$2 sha=$3 dst=$4
    local file="$root/downloads/${project##*/}-${revision##*/}.tar.gz"
    if [[ ! -f $file ]]; then
        curl --fail --location --retry 3 "https://codeload.github.com/$project/tar.gz/$revision" -o "$file.part"
        mv "$file.part" "$file"
    fi
    echo "$sha  $file" | sha256sum --check
    mkdir -p "$dst"
    tar -xzf "$file" --strip-components=1 -C "$dst"
}

case "$flavor" in
    qualcomm)
        unpack qualcomm/qemu refs/tags/hexagon-sysemu-28-sept-2026 \
            289d61ea151c80cdc7b5e03c412948c633d6e584f9797872d746d450a7cf5d17 source
        targets=hexagon-linux-user,hexagon-softmmu
        programs=(qemu-hexagon qemu-system-hexagon)
        ;;
    upstream)
        # Includes User-to-Guest routing, SSR.UM preservation and access
        # checks for S and G transfers missing from the September build.
        unpack qemu/qemu 20c0565dea3cafee2ac9f1e9e28b4ee2b1df7746 \
            d8deece0b54f703d197926b4796485f1aac7fca1e7d4e0d3bd6a0a70abd9afc2 source
        targets=hexagon-linux-user,hexagon-softmmu
        programs=(qemu-hexagon qemu-system-hexagon)
        ;;
    *) echo "unknown Hexagon oracle: $flavor" >&2; exit 2 ;;
esac
unpack qemu/dtc b6910bec11614980a21e46fbccc35934b671bd81 \
    e115f987eec23a1ba25150a46ced1675de3716072d3b4905afb3a9cda0f007c7 source/subprojects/dtc
unpack qemu/keycodemapdb f5772a62ec52591ff6870b7e8ef32482371f22c6 \
    d014b53382dbb17b8196ad12f50de7f20d0ef1b9f7d54b0be51a6cbb14209195 source/subprojects/keycodemapdb
unpack qemu/berkeley-softfloat-3 b64af41c3276f97f0e181920400ee056b9c88037 \
    faae889814ea6a292f7ca03d9b36e6c7e95bab2a64777804883cc822b8d48757 source/subprojects/berkeley-softfloat-3
unpack qemu/berkeley-testfloat-3 e7af9751d9f9fd3b47911f51a5cfd08af256a9ab \
    e7a09d51dc7e96cb8422c919c85fc3833d4f788567638c9162ef5cd7db59b1df source/subprojects/berkeley-testfloat-3
for dep in berkeley-softfloat-3 berkeley-testfloat-3; do
    cp -R "source/subprojects/packagefiles/$dep/." "source/subprojects/$dep/"
done
mkdir -p build
cd build
../source/configure --target-list="$targets" --disable-download \
    --disable-docs --disable-werror --disable-tools --enable-fdt=internal \
    --disable-guest-agent --disable-rust --disable-plugins --disable-slirp \
    --disable-gtk --disable-opengl --disable-sdl --disable-vnc --disable-curl --disable-kvm
ninja -j "${JOBS:-3}" "${programs[@]}"
for program in "${programs[@]}"; do
    "./$program" --version
done
