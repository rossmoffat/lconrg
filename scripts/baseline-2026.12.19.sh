#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: bash scripts/baseline-2026.12.19.sh OUTPUT_DIRECTORY" >&2
    exit 2
fi

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
tag=v2026.12.19
revision=3b9079a58c316b97a24758416077be1e63102229
wheel=lconrg_uk-2026.12.19-py3-none-any.whl
wheel_url=https://files.pythonhosted.org/packages/ba/95/51ee5d296b9a2a18db959ac53741c41e2887919b4f30d60d51243cc258f6/$wheel
wheel_sha256=2ed630871c866072daae6e6f4d18d74a10d9d8a22c718e54ec5c8ac9f04e391b

mkdir -p "$1"
output=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/release"

test "$(git -C "$repo" rev-parse "refs/tags/$tag^{commit}")" = "$revision"
git -C "$repo" archive "$revision" | tar -x -C "$work/release"
curl -fsSL "$wheel_url" -o "$work/$wheel"
cd "$work"
printf '%s  %s\n' "$wheel_sha256" "$wheel" | sha256sum --check

uv --version
uv venv --python 3.12.14 "$work/venv"
python="$work/venv/bin/python"
"$python" -I - "$work/$wheel" "$work/release/src/lconrg" <<'PY'
from pathlib import Path
import sys
from zipfile import ZipFile

wheel, source = map(Path, sys.argv[1:])
expected = {
    path.relative_to(source.parent).as_posix(): path.read_bytes()
    for path in source.rglob("*")
    if path.is_file()
}
with ZipFile(wheel) as archive:
    actual = {
        name: archive.read(name)
        for name in archive.namelist()
        if name.startswith("lconrg/") and not name.endswith("/")
    }
if actual != expected:
    different = sorted(
        name for name in actual.keys() | expected.keys()
        if actual.get(name) != expected.get(name)
    )
    raise SystemExit(f"Wheel package files differ from tag: {different}")
print(f"Wheel matches all {len(expected)} package files at the tag.")
PY

uv export --directory "$work/release" --locked --no-dev --no-emit-workspace \
    --format requirements-txt --output-file "$work/runtime.txt" --quiet
uv pip sync --python "$python" --require-hashes "$work/runtime.txt"
uv pip install --python "$python" --no-deps "$work/$wheel"
uv pip check --python "$python"
"$python" --version
uv pip list --python "$python"
"$python" -I "$repo/tests/baseline_2026_12_19.py" "$work/release" "$output"
