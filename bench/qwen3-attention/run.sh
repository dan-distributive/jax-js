#!/bin/bash
# Each invocation is one fresh browser session. Results are JSON.
#   ./run.sh results/x.json warm '{"specs":["score@local","flash@fa2","fused@local"]}'
#   ./run.sh results/x.json warm '{"specs":["score@local","fused@local"],"reps":10}'
#   __GL_SHADER_DISK_CACHE=0 ./run.sh results/x.json cold '{"spec":"fused@local"}'
set -e
cd "$(dirname "$0")"
mkdir -p "$(dirname "$1")"
out=$(realpath -m "$1"); mode=$2; args=$3
name="case-$$.test.mjs"
cat > "$name" <<JS
import { test } from "vitest";
import { commands } from "vitest/browser";
import * as w from "/workload.mjs";
test("$mode", async () => {
  const r = await w.$mode($args);
  await commands.writeFile("$out", JSON.stringify(r));
});
JS
trap 'rm -f "$name"' EXIT
QB_TEST="$name" npx vitest run --config vitest.config.mjs >"$out.log" 2>&1 || { tail -40 "$out.log"; exit 1; }
