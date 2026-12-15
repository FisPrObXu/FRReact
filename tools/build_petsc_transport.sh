#!/usr/bin/env bash
# Build the qualified optional sparse parallel LU stack in a user-owned prefix.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
sources=$(realpath -- "${1:-$root/var/cache/petsc-sources}")
prefix=$(realpath -m -- "${2:-$root/var/runtime/petsc/distributed-3.26.1}")
if [[ -e "$prefix" ]]; then
    echo "Select a new install prefix to preserve the existing runtime." >&2
    exit 2
fi
(
    cd -- "$sources"
    sha256sum --check <<'HASHES'
a4dc46c1b4403545ac2274741ce10801366c4a9a7b2683b678d18f6663b93496  petsc-3.26.1.tar.gz
c80a1c2edaaa451ee9a54e005e5f3f56dc55cabe2b0a8d7acf5a1447a648157a  superlu_dist-9.2.1.tar.gz
HASHES
)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
tar -xzf "$sources/petsc-3.26.1.tar.gz" -C "$work"
cd -- "$work/petsc-3.26.1"
./configure PETSC_ARCH=arch-frreact --prefix="$prefix" \
    --with-cc=mpicc --with-cxx=mpicxx --with-fc=0 --with-debugging=0 \
    --with-c2html=0 --with-make-np=4 --download-superlu_dist="$sources/superlu_dist-9.2.1.tar.gz"
make PETSC_DIR="$PWD" PETSC_ARCH=arch-frreact -j4 all
make PETSC_DIR="$PWD" PETSC_ARCH=arch-frreact install
