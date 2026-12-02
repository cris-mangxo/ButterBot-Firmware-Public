#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 7 || ( $3 != host && $3 != esp32s3 ) ||
      ( $# -ge 4 && $4 != --oppose-pool ) ||
      ( $# -ge 5 && $5 != --skip-empty-history ) ||
      ( $# -ge 6 && ( $3 != esp32s3 || $6 != --release-fsg-results ) ) ||
      ( $# == 7 && $7 != --paged-fsg-history ) ]]; then
    printf 'Usage: %s POCKETSPHINX_GIT LOCAL_OUTPUT_DIR host|esp32s3 [--oppose-pool [--skip-empty-history [--release-fsg-results [--paged-fsg-history]]]]\n' "$0" >&2
    exit 2
fi

source_pin=a9ec4b881de75771d8e6b8ded2823266589cbd5d
patch="$(cd -- "$(dirname -- "$0")" && pwd)/pocketsphinx-5.0.4-xtensa.patch"
mkdir -- "$2"
output="$(cd -- "$2" && pwd)"
mkdir -- "$output/source"
vendor_git="$(cd -- "$1" && pwd)"
git -C "$vendor_git" archive "$source_pin" | tar -x -C "$output/source"
flags=(-G Ninja -DBUILD_TESTING=OFF)
if [[ $3 == esp32s3 ]]; then
    compiler="$(command -v xtensa-esp32s3-elf-gcc)"
    (cd -- "$output/source" && git apply --unidiff-zero --ignore-space-change --check "$patch" &&
        git apply --unidiff-zero --ignore-space-change "$patch")
    optimization=-Os
    if [[ ${6:-} == --release-fsg-results ]]; then
        optimization=-O2
    fi
    flags+=(-DCMAKE_BUILD_TYPE= -DCMAKE_SYSTEM_NAME=Generic -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY
            "-DCMAKE_C_COMPILER=$compiler" -DHAVE_POPEN=0
            "-DMATH_LIBRARY=$("$compiler" -print-file-name=libm.a)"
            "-DCMAKE_C_FLAGS=$optimization -mlongcalls -ffunction-sections -fdata-sections -DBB_CLOCK_FSG_ONLY")
else
    flags+=(-DCMAKE_BUILD_TYPE=Release)
fi
# The laboratory patches use exact offsets from the pinned vendor source.
# Verify each patched file against its Git blob before applying the patch.
check_pinned_file() {
    local relative="$1" expected actual
    expected="$(git -C "$vendor_git" rev-parse "$source_pin:$relative")"
    actual="$(git -C "$vendor_git" hash-object "$output/source/$relative")"
    if [[ $expected != "$actual" ]]; then
        printf 'Pinned PocketSphinx source does not match: %s\n' "$relative" >&2
        exit 2
    fi
}

verify_patched_file() {
    local relative="$1" expected="$2" actual
    actual="$(git -C "$vendor_git" hash-object "$output/source/$relative")"
    if [[ $expected != "$actual" ]]; then
        printf 'PocketSphinx patch output does not match: %s\n' "$relative" >&2
        exit 2
    fi
}

if [[ ${4:-} == --oppose-pool ]]; then
    check_pinned_file src/fsg_search.c
    check_pinned_file src/fsg_search_internal.h
    pool_patch="$(dirname "$patch")/pocketsphinx-5.0.4-fsg-active-pool.patch"
    (cd -- "$output/source" && git apply --unidiff-zero --check "$pool_patch" && git apply --unidiff-zero "$pool_patch")
    verify_patched_file src/fsg_search.c 2c70de27779654c9b3fc55943595dd70747c1d79
    verify_patched_file src/fsg_search_internal.h 694a0eafa28a2244d5a9856f99ddf774242e4654
fi
case ${5:-} in
    --skip-empty-history)
        check_pinned_file src/fsg_history.c
        variant_patch=pocketsphinx-5.0.4-fsg-skip-empty-history.patch
        ;;
    *) variant_patch= ;;
esac
if [[ -n $variant_patch ]]; then
    variant_patch="$(dirname "$patch")/$variant_patch"
    (cd -- "$output/source" && git apply --unidiff-zero --check "$variant_patch" && git apply --unidiff-zero "$variant_patch")
    verify_patched_file src/fsg_history.c a0295834a10c10bd5d92cbbb4553994294b5f670
fi
if [[ ${6:-} == --release-fsg-results ]]; then
    release_patch="$(dirname "$patch")/pocketsphinx-5.0.4-release-fsg-result.patch"
    (cd -- "$output/source" && git apply --check "$release_patch" && git apply "$release_patch")
    verify_patched_file src/fsg_search.c 8f47aed22709baefaa80b430c6d6ecbb69a2edfc
fi
if [[ ${7:-} == --paged-fsg-history ]]; then
    check_pinned_file src/fsg_history.h
    history_patch="$(dirname "$patch")/pocketsphinx-5.0.4-paged-fsg-history.patch"
    (cd -- "$output/source" && git apply --unidiff-zero --check "$history_patch" && git apply --unidiff-zero "$history_patch")
    verify_patched_file src/fsg_history.c 6d09ae7949aa20d1609b56e01775d64c4ab5f848
    verify_patched_file src/fsg_history.h 1f4d88b0f749d36ae77cd4594c32055c258b21db
fi
cmake -S "$output/source" -B "$output/build" "${flags[@]}"
cmake --build "$output/build" --target libpocketsphinx.a
