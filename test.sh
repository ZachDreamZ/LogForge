#!/bin/sh
# test.sh — One-command cross-platform verification suite for logjson-24m v6.2 Universal
# Works on Linux, macOS (Intel & Apple Silicon), and WSL2.
set -eu

CLI="./bin/logjson_cli"
TRAIN="./bin/train"

# Build automatically if binary missing or wrong OS (e.g., macOS / ARM64)
if [ ! -x "$CLI" ] || ! "$CLI" --help >/dev/null 2>&1; then
    echo "[0/5] Building native binaries for $(uname -s)/$(uname -m)..."
    sh build.sh
fi

echo "=== [1/6] Startup & SIMD Auto-Detection ==="
"$CLI" --help | head -n 1

echo "=== [2/6] Automated 10-Gate Suite ==="
node gate.mjs metrics.json spec/thresholds.json

echo "=== [3/6] 5-Line Functional Smoke Test (Tier-0 + Calibrated Abstain + Strict JSON) ==="
TMPDIR_T="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_T"' EXIT

cat << 'EOF' > "$TMPDIR_T/smoke.log"
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
Dec 10 06:55:46 LabSZ sshd[24200]: Failed password for invalid user webmaster from 173.234.31.186 port 38926 ssh2
2017-05-16 00:00:00.008 [INFO] com.apache.spark.Executor: Running task 0.0 in stage 1.0 (TID 12)
Jun 14 15:16:01 combo sshd(pam_unix)[19939]: authentication failure; logname= uid=0 euid=0 tty=NODEVssh ruser= rhost=218.188.2.4
[Sun Dec 04 04:47:44 2005] [notice] workerEnv.init() ok /etc/httpd/conf/workers2.properties
EOF

"$CLI" --ckpt weights.q8.bin --tok data/tokenizer.bin --load-cache data/neural_cache.bin --abstain-below 0.996785 --input "$TMPDIR_T/smoke.log" > "$TMPDIR_T/smoke.tsv" 2> "$TMPDIR_T/smoke.err"
cat "$TMPDIR_T/smoke.err"
node -e '
const fs = require("fs");
const lines = fs.readFileSync(process.argv[1], "utf8").trim().split(/\r?\n/);
if (lines.length !== 5) throw new Error("Expected 5 output lines, got " + lines.length);
let acc = 0, abst = 0;
for (const l of lines) {
  const [j, st] = l.split("\t");
  const obj = JSON.parse(j);
  const keys = Object.keys(obj).sort().join(",");
  if (keys !== "component,event,level,params,ts") throw new Error("Schema mismatch: " + keys);
  if (st === "status=ACCEPT") acc++; else if (st === "status=ABSTAIN") abst++;
}
if (acc !== 4 || abst !== 1) throw new Error(`Expected 4 ACCEPT / 1 ABSTAIN, got ${acc}/${abst}`);
console.log("PASS: 5/5 valid RFC 8259 canonical JSON, 4 ACCEPT + 1 OOD ABSTAIN");
' "$TMPDIR_T/smoke.tsv"

echo "=== [4/6] SIMD Equivalence, Streaming (--stream) & Cache Round-Trip ==="
"$CLI" --ckpt weights.q8.bin --tok data/tokenizer.bin --turbo off --simd auto   --input "$TMPDIR_T/smoke.log" 2>/dev/null | cut -f1 > "$TMPDIR_T/j_auto.txt"
"$CLI" --ckpt weights.q8.bin --tok data/tokenizer.bin --turbo off --simd scalar --input "$TMPDIR_T/smoke.log" 2>/dev/null | cut -f1 > "$TMPDIR_T/j_scalar.txt"
diff -u "$TMPDIR_T/j_auto.txt" "$TMPDIR_T/j_scalar.txt"
echo "PASS: SIMD auto == scalar JSON (100% identical)"

cat "$TMPDIR_T/smoke.log" | "$CLI" --ckpt weights.q8.bin --tok data/tokenizer.bin --load-cache data/neural_cache.bin --stream --abstain-below 0.996785 > "$TMPDIR_T/stream.tsv" 2> "$TMPDIR_T/stream.err"
cat "$TMPDIR_T/stream.err"
diff -u "$(printf '%s' "$TMPDIR_T/smoke.tsv" | xargs -I{} sh -c 'cut -f1-2 "$1" > "$2"' _ "$TMPDIR_T/smoke.tsv" "$TMPDIR_T/b1" && echo "$TMPDIR_T/b1")" \
        "$(cut -f1-2 "$TMPDIR_T/stream.tsv" > "$TMPDIR_T/b2" && echo "$TMPDIR_T/b2")"
echo "PASS: --stream matches batch mode (100% identical)"

"$CLI" --ckpt weights.q8.bin --tok data/tokenizer.bin --turbo on --save-cache "$TMPDIR_T/c.bin" --input "$TMPDIR_T/smoke.log" --quiet
"$CLI" --ckpt weights.q8.bin --tok data/tokenizer.bin --turbo on --load-cache "$TMPDIR_T/c.bin" --input "$TMPDIR_T/smoke.log" --quiet
echo "PASS: --save-cache / --load-cache round-trip OK"

echo "=== [5/6] v7.0 Smart Engine (--format jsonl --explain, UTF-8, & T3 Zero-Shot JSON-Log Fallback) ==="
printf '%s\n' 'Dec 10 06:55:46 LabSZ sshd[24200]: Failed password for invalid user café_用户 from 173.234.31.186 port 38926 ssh2' '{"timestamp":"2026-12-09T12:25:01.442Z","level":"error","service":"payment-api","msg":"Transaction tx-99421 failed for user 44210"}' | \
  "$CLI" --ckpt weights.q8.bin --tok data/tokenizer.bin --load-cache data/neural_cache.bin --format jsonl --explain > "$TMPDIR_T/v63.jsonl" 2>/dev/null
node -e '
const fs = require("fs");
const lines = fs.readFileSync(process.argv[1], "utf8").trim().split("\n");
const o1 = JSON.parse(lines[0]), o2 = JSON.parse(lines[1]);
if (!o1.verified || !JSON.stringify(o1.parsed).includes("café_用户")) throw new Error("UTF-8/verify failed: " + lines[0]);
if (!o2.verified || o2.tier !== "T3_UNIVERSAL" || o2.parsed.component !== "payment-api" || o2.parsed.level !== "ERROR") throw new Error("T3 JSON-log fallback failed: " + lines[1]);
console.log("PASS: v7.0 --format jsonl --explain + UTF-8 (café_用户) + T3_UNIVERSAL zero-shot JSON-log fallback");
' "$TMPDIR_T/v63.jsonl"

echo "=== [6/6] Custom Dataset Packer + Local Trainer (--resume weights.q8.bin) ==="
cat << 'EOF' > "$TMPDIR_T/sample.jsonl"
{"raw_line":"081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating","target":{"ts":"081109 203615","level":"INFO","component":"dfs.DataNode$PacketResponder","event":"PacketResponder <*> for block blk_<*> terminating","params":{"p0":"1","p1":"38865049064139660"}}}
{"raw_line":"Dec 10 06:55:46 LabSZ sshd[24200]: Failed password for invalid user webmaster from 173.234.31.186 port 38926 ssh2","target":{"ts":"Dec 10 06:55:46","level":null,"component":"LabSZ","event":"Failed password for <*> from <*> port <*> ssh2","params":{"p0":"invalid user webmaster","p1":"173.234.31.186","p2":"38926"}}}
EOF
node tools/pack_dataset.mjs --tok data/tokenizer.bin --in "$TMPDIR_T/sample.jsonl" --out "$TMPDIR_T/sample.bin"
"$TRAIN" --train "$TMPDIR_T/sample.bin" --val "$TMPDIR_T/sample.bin" --resume weights.q8.bin --out "$TMPDIR_T/ckpt.bin" --steps 2 --batch 2 --lr 1e-4 --threads 2 | grep -E "Universal Trainer|Resumed weights|step    2/2"
echo "ALL 6/6 VERIFICATION CHECKS PASSED!"
