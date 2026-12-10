#!/usr/bin/env node
// tools/pack_dataset.mjs — Zero-dependency custom dataset packer for logjson-24m.
// Converts JSONL lines ({"raw_line": "...", "target": {"ts":..., "level":..., "component":..., "event":..., "params":{...}}})
// into binary token files (tokens_*.bin) readable by bin/train and bin/infer.
//
// Usage:
//   node tools/pack_dataset.mjs --tok data/tokenizer.bin --in my_logs.jsonl --out my_tokens.bin

import fs from "node:fs";

const TOK_BOS = 257;
const TOK_SEP = 258;
const TOK_EOS = 259;
const MAX_SEQ = 512;

function parseArgs(argv) {
  const args = { tok: "data/tokenizer.bin", in: "", out: "" };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--tok" && i + 1 < argv.length) args.tok = argv[++i];
    else if (argv[i] === "--in" && i + 1 < argv.length) args.in = argv[++i];
    else if (argv[i] === "--out" && i + 1 < argv.length) args.out = argv[++i];
    else if (argv[i] === "--help" || argv[i] === "-h") {
      console.log("Usage: node tools/pack_dataset.mjs --tok data/tokenizer.bin --in <file.jsonl> --out <tokens.bin>");
      process.exit(0);
    }
  }
  if (!args.in || !args.out) {
    console.error("ERROR: --in and --out are required. Run with --help for usage.");
    process.exit(1);
  }
  return args;
}

function loadTokenizer(path) {
  const buf = fs.readFileSync(path);
  let off = 0;
  const vocabSize = buf.readUInt32LE(off); off += 4;
  const numMerges = buf.readUInt32LE(off); off += 4;
  const rankMap = new Map();
  for (let i = 0; i < numMerges; i++) {
    const a = buf.readUInt16LE(off); off += 2;
    const b = buf.readUInt16LE(off); off += 2;
    const id = buf.readUInt16LE(off); off += 2;
    rankMap.set((a << 16) | b, { rank: i, id });
  }
  return { vocabSize, numMerges, rankMap };
}

function bpeEncode(str, rankMap) {
  const bytes = Buffer.from(str, "utf8");
  let ids = new Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) ids[i] = bytes[i];

  while (ids.length >= 2) {
    let bestRank = 0x7fffffff;
    let bestId = -1;
    let bestPos = -1;
    for (let i = 0; i + 1 < ids.length; i++) {
      const m = rankMap.get((ids[i] << 16) | ids[i + 1]);
      if (m && m.rank < bestRank) {
        bestRank = m.rank;
        bestId = m.id;
        bestPos = i;
      }
    }
    if (bestPos < 0) break;
    const next = [];
    for (let i = 0; i < ids.length; i++) {
      if (i + 1 < ids.length && ids[i] === ids[bestPos] && ids[i + 1] === ids[bestPos + 1]) {
        next.push(bestId);
        i++;
      } else {
        next.push(ids[i]);
      }
    }
    ids = next;
  }
  return ids;
}

function canonicalTarget(t) {
  const params = {};
  if (t.params && typeof t.params === "object") {
    const keys = Object.keys(t.params).sort((a, b) => Number(a.slice(1)) - Number(b.slice(1)));
    for (const k of keys) params[k] = String(t.params[k]);
  }
  return JSON.stringify({
    ts: t.ts ?? null,
    level: t.level ?? null,
    component: t.component ?? null,
    event: String(t.event ?? ""),
    params,
  });
}

const args = parseArgs(process.argv);
const tz = loadTokenizer(args.tok);
const rawLines = fs.readFileSync(args.in, "utf8").split(/\r?\n/).filter((l) => l.trim().length > 0);

const samples = [];
let skipped = 0;
for (let i = 0; i < rawLines.length; i++) {
  const obj = JSON.parse(rawLines[i]);
  if (typeof obj.raw_line !== "string" || !obj.target || typeof obj.target !== "object") {
    skipped++;
    continue;
  }
  const rawToks = bpeEncode(obj.raw_line, tz.rankMap);
  const jsonToks = bpeEncode(canonicalTarget(obj.target), tz.rankMap);
  const maxRaw = Math.max(1, MAX_SEQ - jsonToks.length - 3);
  const clippedRaw = rawToks.length > maxRaw ? rawToks.slice(0, maxRaw) : rawToks;
  const toks = [TOK_BOS, ...clippedRaw, TOK_SEP, ...jsonToks, TOK_EOS];
  if (toks.length > MAX_SEQ) {
    skipped++;
    continue;
  }
  const sepPos = 1 + clippedRaw.length;
  samples.push({ sepPos, toks });
}

let totalBytes = 4;
for (const s of samples) totalBytes += 4 + s.toks.length * 2;
const out = Buffer.allocUnsafe(totalBytes);
let off = 0;
out.writeUInt32LE(samples.length, off); off += 4;
for (const s of samples) {
  out.writeUInt16LE(s.toks.length, off); off += 2;
  out.writeUInt16LE(s.sepPos, off); off += 2;
  for (let k = 0; k < s.toks.length; k++) {
    out.writeUInt16LE(s.toks[k], off); off += 2;
  }
}

fs.writeFileSync(args.out, out);
console.log(`Packed ${samples.length} samples (skipped=${skipped}) -> ${args.out} (${out.length} bytes)`);
