#!/bin/sh
# Runs the same checks as CI. Use before pushing: sh scripts/check.sh
set -eu
cd "$(dirname "$0")/.."

cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
echo "all checks passed"
