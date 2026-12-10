#!/usr/bin/env node
// train/augment_values.mjs — Zero-leakage value-randomization augmentation (strictly from train.jsonl ONLY).
// Mutates timestamps, years, weekdays, IPs, numeric params, and hex IDs consistently in BOTH raw_line and target
// so the Pointer-Generator cannot memorize training digits and must copy verbatim from the input prefix.

import fs from "node:fs";
import path from "node:path";

const ROOT = process.cwd();
const trainRecs = fs.readFileSync(path.join(ROOT, "data/splits/train.jsonl"), "utf8").trim().split("\n").map(JSON.parse);

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rng = mulberry32(998877);
const rint = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
const pad2 = (n) => String(n).padStart(2, "0");

const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function mutateStringDigits(s) {
  // Replace digits with random digits while preserving length & punctuation (dates/IPs/IDs/numbers)
  let out = "";
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c >= "0" && c <= "9") out += String(rint(0, 9));
    else out += c;
  }
  return out;
}

function mutateTimestamp(ts) {
  if (!ts) return ts;
  let s = ts;
  // Mutate weekday / month / year if present
  for (const d of DAYS) {
    if (s.includes(d)) { s = s.replace(d, DAYS[rint(0, 6)]); break; }
  }
  for (const m of MONTHS) {
    if (s.includes(m)) { s = s.replace(m, MONTHS[rint(0, 11)]); break; }
  }
  s = s.replace(/\b20\d{2}\b/, String(rint(2015, 2028)));
  s = s.replace(/\b(\d{2}):(\d{2}):(\d{2})\b/, () => `${pad2(rint(0, 23))}:${pad2(rint(0, 59))}:${pad2(rint(0, 59))}`);
  return s;
}

function mutateParamVal(v) {
  if (/^\d{1,3}(\.\d{1,3}){3}$/.test(v)) {
    return `${rint(10, 223)}.${rint(0, 255)}.${rint(0, 255)}.${rint(1, 254)}`;
  }
  if (/^-?\d+$/.test(v) && v.length >= 2) {
    const neg = v.startsWith("-") ? "-" : "";
    const digits = v.slice(neg.length);
    return neg + mutateStringDigits(digits);
  }
  if (/^0x[0-9a-fA-F]+$/.test(v)) {
    const hex = "0123456789abcdef";
    let h = "0x";
    for (let i = 2; i < v.length; i++) h += hex[rint(0, 15)];
    return h;
  }
  return v;
}

const combined = [];
// Keep all 20,996 original train records
for (const r of trainRecs) combined.push({ raw_line: r.raw_line, target: r.target });

// Add 14,000 value-mutated copies (forcing true copy-pointer generalization)
for (let i = 0; i < 14000; i++) {
  const src = trainRecs[Math.floor(rng() * trainRecs.length)];
  let raw = src.raw_line;
  const tgt = {
    ts: src.target.ts,
    level: src.target.level,
    component: src.target.component,
    event: src.target.event,
    params: { ...src.target.params },
  };

  if (tgt.ts && raw.includes(tgt.ts)) {
    const newTs = mutateTimestamp(tgt.ts);
    raw = raw.replace(tgt.ts, newTs);
    tgt.ts = newTs;
  }

  for (const [k, v] of Object.entries(tgt.params)) {
    if (v.length >= 2 && raw.includes(v)) {
      const nv = mutateParamVal(v);
      if (nv !== v) {
        raw = raw.replace(v, nv);
        tgt.params[k] = nv;
      }
    }
  }
  combined.push({ raw_line: raw, target: tgt });
}

// Encode with data/tokenizer.bin
const tokBin = fs.readFileSync(path.join(ROOT, "data/tokenizer.bin"));
const numMerges = tokBin.readUInt32LE(4);
let off = 8;
const mergeRank = new Map();
for (let i = 0; i < numMerges; i++) {
  mergeRank.set((tokBin.readUInt16LE(off) << 16) | tokBin.readUInt16LE(off + 2), { rank: i, id: tokBin.readUInt16LE(off + 4) });
  off += 6;
}
const FORB = new Set(['"'.charCodeAt(0), "{".charCodeAt(0), "}".charCodeAt(0), ":".charCodeAt(0), ",".charCodeAt(0), "\\".charCodeAt(0), 10, 13]);
function encChunk(buf) {
  if (!buf.length) return [];
  if (buf.length === 1) return [buf[0]];
  let t = Array.from(buf);
  while (t.length >= 2) {
    let br = Infinity, bi = -1, bid = -1;
    for (let i = 0; i + 1 < t.length; i++) {
      const e = mergeRank.get((t[i] << 16) | t[i + 1]);
      if (e && e.rank < br) { br = e.rank; bi = i; bid = e.id; }
    }
    if (bi === -1) break;
    const nx = [];
    for (let i = 0; i < t.length; i++) {
      if (i + 1 < t.length && t[i] === t[bi] && t[i + 1] === t[bi + 1]) { nx.push(bid); i++; }
      else nx.push(t[i]);
    }
    t = nx;
  }
  return t;
}
function encStr(str) {
  const buf = Buffer.from(str, "utf8"), out = [];
  let st = 0;
  const fl = (sub) => {
    let ws = 0;
    for (let j = 1; j < sub.length; j++) if (sub[j] === 32 && sub[j - 1] !== 32) { out.push(...encChunk(sub.subarray(ws, j))); ws = j; }
    if (ws < sub.length) out.push(...encChunk(sub.subarray(ws)));
  };
  for (let i = 0; i < buf.length; i++) if (FORB.has(buf[i])) { if (i > st) fl(buf.subarray(st, i)); out.push(buf[i]); st = i + 1; }
  if (st < buf.length) fl(buf.subarray(st));
  return out;
}

const parts = [Buffer.alloc(4)];
parts[0].writeUInt32LE(combined.length, 0);
for (const rec of combined) {
  const inT = encStr(rec.raw_line), outT = encStr(JSON.stringify(rec.target));
  const seq = [257, ...inT, 258, ...outT, 259], sep = 1 + inT.length;
  const b = Buffer.alloc(4 + seq.length * 2);
  b.writeUInt16LE(seq.length, 0); b.writeUInt16LE(sep, 2);
  for (let i = 0; i < seq.length; i++) b.writeUInt16LE(seq[i], 4 + i * 2);
  parts.push(b);
}
fs.writeFileSync(path.join(ROOT, "data/tokens_train_valrand.bin"), Buffer.concat(parts));
console.log(`Built data/tokens_train_valrand.bin: ${combined.length} total examples (20996 real + 14000 value-randomized)`);
