#!/bin/bash
# Build the HIP release and run every check that needs no GPU.
# Arguments are passed to CMake. JOBS limits each of the two parallel lanes.
set -euo pipefail
cd "$(dirname "$0")/.."
jobs=${JOBS:-$(nproc)}
export CARGO_BUILD_JOBS=$jobs CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 PYTHONDONTWRITEBYTECODE=1
step() { echo "== $1 $(date +%T)"; }

want=$(sed -n 's/^channel = "\(.*\)"$/\1/p' rust-toolchain.toml)
have=$(rustc --version | cut -d' ' -f2)
if [ -z "$want" ] || [ "$have" != "$want" ]; then
    echo "rustc $have found, rust-toolchain.toml requires ${want:-a channel}" >&2
    exit 1
fi
if git rev-parse --git-dir >/dev/null 2>&1; then
    echo "revision $(git rev-parse HEAD)$(test -z "$(git status --porcelain)" || echo ' with local changes')"
fi

mkdir -p kernels/build
kernels() {
    cmake -S kernels -B kernels/build -DCMAKE_BUILD_TYPE=Release "$@"
    cmake --build kernels/build -j"$jobs" --target vegart_kernels bench_nemo_hardware
    cmake --build kernels/build -j"$jobs" --target audit_zero_spill
}
step "kernels in background"
kernels "$@" > kernels/build/checked.log 2>&1 &
lane=$!
trap 'kill "$lane" 2>/dev/null || true' EXIT

step clippy
cargo clippy -q --locked --workspace --all-targets -- -D warnings
step tests
cargo test -q --locked --workspace
cargo test -q --locked -p vegart-cli --example prefill_trials
python3 -B -m unittest discover -s scripts
step "wait for kernels"
if ! wait "$lane"; then
    trap - EXIT
    tail -40 kernels/build/checked.log >&2
    exit 1
fi
trap - EXIT
tail -1 kernels/build/checked.log

step "clippy with HIP"
cargo clippy -q --locked --workspace --all-targets --features hip -- -D warnings
step "HIP test binaries, built but not run"
cargo test --locked --release -p vegart-hip --features hip --no-run
step release
cargo build -q --locked --release -p vegart-cli --features hip --bin vegart --example prefill_trials
sha256sum target/release/vegart target/release/examples/prefill_trials kernels/build/bench_nemo_hardware
step BUILD_OK
