#!/bin/sh
# build.sh — Universal POSIX build script for logjson-24m v15.0
# Works on: Any Linux distro (Ubuntu, Debian, Fedora, Arch, RHEL, Alpine/musl),
#           macOS (Intel x86-64 & Apple Silicon M1-M4 ARM64), WSL2, FreeBSD.
# Zero external dependencies (no OpenMP, no BLAS, no Python).
set -eu

OS="$(uname -s)"
ARCH="$(uname -m)"
CXX="${CXX:-}"

if [ -z "$CXX" ]; then
    if command -v clang++ >/dev/null 2>&1 && [ "$OS" = "Darwin" ]; then
        CXX="clang++"
    elif command -v g++ >/dev/null 2>&1; then
        CXX="g++"
    elif command -v clang++ >/dev/null 2>&1; then
        CXX="clang++"
    elif command -v c++ >/dev/null 2>&1; then
        CXX="c++"
    else
        echo "ERROR: No C++17 compiler found (install g++ or clang++ / Xcode Command Line Tools)." >&2
        exit 1
    fi
fi

mkdir -p bin

# Portable flags:
# - On x86-64, train/platform.hpp dispatches AVX-512 VNNI / AVX2 / Scalar at runtime
#   so -march=x86-64 produces a binary that NEVER triggers SIGILL on any x86-64 CPU.
# - On ARM64 (Apple Silicon / Linux ARM64), use native NEON (+dotprod when supported).
CXXFLAGS="-O3 -std=c++17 -pthread"
if [ "$OS" = "Linux" ] && [ "$CXX" = "g++" ]; then
    CXXFLAGS="$CXXFLAGS -static-libstdc++ -static-libgcc"
fi
case "$ARCH" in
    x86_64|amd64)
        CXXFLAGS="$CXXFLAGS -march=x86-64"
        ;;
    arm64|aarch64)
        if [ "$OS" = "Darwin" ]; then
            CXXFLAGS="$CXXFLAGS -mcpu=apple-m1"
        else
            if [ -r /proc/cpuinfo ] && grep -q asimddp /proc/cpuinfo; then
                CXXFLAGS="$CXXFLAGS -march=armv8.2-a+dotprod"
            else
                CXXFLAGS="$CXXFLAGS -march=armv8-a"
            fi
        fi
        ;;
esac

echo "Building logjson-24m v15.0 Universal ($OS / $ARCH) with $CXX..."
"$CXX" $CXXFLAGS train/cli.cpp -o bin/logjson_cli
"$CXX" $CXXFLAGS train/infer.cpp -o bin/infer
"$CXX" $CXXFLAGS train/train.cpp -o bin/train

echo "Build complete:"
echo "  bin/logjson_cli"
echo "  bin/infer"
echo "  bin/train"
./bin/logjson_cli --help | head -n 1
