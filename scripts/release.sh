#!/bin/bash
# release.sh — build a release of kinfer: for Apple Silicon with llama.cpp and
# kinfer's patch (build-libs.sh) inside, the version stamped in, packed as
# dist/kinfer-VERSION-darwin-arm64.tar.gz with its .sha256; then Linux and
# Windows, x86-64 and arm64, on upstream's CPU libraries (package-other.sh).
#
#   KINMETAL=path/to/kinmetal scripts/release.sh v0.1.0                     the patched llama.cpp from GitHub's source tarball
#   KINMETAL=path/to/kinmetal scripts/release.sh v0.1.0 llama-b11998.tgz    that tarball, already downloaded
#
# KINMETAL is the kinMetal engine (github.com/LocalKinAI/kinmetal, `cargo build
# --release` on an Apple Silicon Mac), packed beside kinfer, where kinfer looks
# for it first; kinfer uses it for the models it runs unless KINFER_METAL=0.
#
# It builds from a copy of the commit checked out (git archive), so a release
# is a commit, and the checkout's own libraries are left as they are.
set -euo pipefail

VERSION=${1:?usage: scripts/release.sh VERSION [llama.cpp source tarball]}
SRC=${2:-}
KINMETAL=${KINMETAL:?KINMETAL=path/to/kinmetal: the kinMetal engine to pack beside kinfer}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
if ! file "$KINMETAL" | grep -q "Mach-O 64-bit executable arm64"; then
  echo "release.sh: $KINMETAL is not an Apple Silicon program" >&2
  exit 1
fi
if [ -n "$(git -C "$ROOT" status --porcelain)" ]; then
  echo "release.sh: the checkout has uncommitted changes, and a release is built from a commit" >&2
  exit 1
fi
if [ -n "$SRC" ]; then
  SRC=$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
git -C "$ROOT" archive HEAD | tar -x -C "$WORK"
"$WORK/scripts/build-libs.sh" ${SRC:+"$SRC"}

NAME=kinfer-$VERSION-darwin-arm64
mkdir -p "$WORK/$NAME" "$ROOT/dist"
(cd "$WORK" && GOOS=darwin GOARCH=arm64 go build -trimpath \
  -ldflags "-s -w -X main.version=$VERSION" -o "$NAME/kinfer" ./cmd/kinfer)
cp "$WORK/LICENSE" "$WORK/README.md" "$WORK/$NAME/"
cp "$KINMETAL" "$WORK/$NAME/kinmetal"
chmod 755 "$WORK/$NAME/kinmetal"
tar -C "$WORK" -czf "$ROOT/dist/$NAME.tar.gz" "$NAME"
(cd "$ROOT/dist" && shasum -a 256 "$NAME.tar.gz" > "$NAME.tar.gz.sha256")

"$WORK/$NAME/kinfer" version
echo "kinmetal: $(shasum -a 256 "$WORK/$NAME/kinmetal" | cut -d' ' -f1)"
ls -l "$ROOT/dist/$NAME.tar.gz"

for target in "linux amd64" "linux arm64" "windows amd64" "windows arm64"; do
  # shellcheck disable=SC2086  # the target is two words on purpose
  bash "$ROOT/scripts/package-other.sh" "$VERSION" $target
done
