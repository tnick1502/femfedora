#!/bin/sh
# Usage: deployment/g1/build.sh /path/to/femfedora-app-ml /path/to/new-build
set -eu
src=$(cd "$(dirname "$0")" && pwd)
app=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
cd "$app"
test -x node_modules/.bin/esbuild
mkdir -p "$out/server/modules/ml"
cp -R server/modules/ml/sql "$out/server/modules/ml/"
cp scripts/ml-stage/fixture.sql "$out/base.sql"
cp "$src"/Dockerfile "$src"/fixtures.sql "$src"/provision.py "$src"/compose.override.yaml "$src"/g1.conf "$src"/explain.py "$out/"
cp -R "$src"/public "$out/"
cp -R "$src/../../emo_core/demo/fonts" "$out/public/"
sed -e 's|/demo/fonts/|fonts/|g' -e '/^\.sprite/,$d' "$src/../../emo_core/demo/styles.css" > "$out/public/emo.css"
bundle() {
    node_modules/.bin/esbuild --bundle --platform=node --target=node22 --external:pg-native --outfile="$out/$1.cjs" "$2"
}
bundle migrate scripts/migrate-ml.ts
node_modules/.bin/esbuild --bundle --platform=node --target=node22 --external:pg-native --loader=ts --sourcefile=worker.ts --outfile="$out/server.cjs" <"$src/worker.ts"
node_modules/.bin/esbuild --bundle --platform=node --target=node22 --external:pg-native \
    --loader=ts --sourcefile=gateway.ts --outfile="$out/gateway.cjs" <"$src/gateway.ts"
