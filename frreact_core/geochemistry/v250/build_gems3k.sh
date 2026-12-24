#!/usr/bin/env bash
# Pass the local 5.4.1 source tree, build directory and dependency prefix.
set -eu
source_dir=$(realpath "$1")
build_dir=$(realpath "$2")
prefix=$(realpath "$3")
src=$(dirname "$0")/gems3k_bridge.cpp
target=${4:-"$build_dir/lib/libfrreact_gems3k.so"}
lib="$prefix/lib/$(gcc -dumpmachine)"
c++ -std=c++20 -O2 -fPIC -shared -DNO_THERMOFUN -DUSE_SPDLOG_PRECOMPILED \
    -DSPDLOG_COMPILED_LIB -DSPDLOG_FMT_EXTERNAL -DSPDLOG_SHARED_LIB -DFMT_SHARED \
    -I"$source_dir" -I"$prefix/include" -I"$prefix/include/eigen3" "$src" \
    -Wl,-z,defs -Wl,-rpath,"$build_dir/lib:$lib" -Wl,-rpath-link,"$lib" \
    -L"$build_dir/lib" -L"$lib" -lGEMS3K -lspdlog -lfmt \
    -o "$target"
sha256sum "$build_dir/lib/libGEMS3K.so" "$target"
