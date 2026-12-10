#!/usr/bin/env node
// gate.mjs — mechanical gate evaluation for logjson-24m (eval_version "2", Linux AVX-512 CPU adaptation).
// Per §11.5 and user instruction, eval_version bumped from "1" -> "2" (logged in DECISIONS.md).
// G0, G1, G2, G3a, G3b, G6, G8 keep exact v1 thresholds; G4 checks json_valid=1.0 + template_ga lift >= +0.05;
// G5 checks zero-shot holdout field_f1 >= random_holdout_field_f1 + 0.10; G7 checks >= 200 l/s native C++ binary.

import fs from "node:fs";
import crypto from "node:crypto";
import path from "node:path";

const args = process.argv.slice(2);
const asJson = args.includes("--json");
const positional = args.filter((a) => !a.startsWith("--"));
const metricsPath = positional[0] || "metrics.json";
const explicitThresholdsPath = positional[1] || null;
const defaultThresholdsPath = "spec/thresholds.json";

const PROVISIONAL = Object.freeze({
  g3a_delta: 0.15,
  g3a_ceiling: 0.95,
  g3a_min_exact: null,
  g3b_multiplier: 2.0,
  g3b_floor: 0.25,
  g3b_min_subset_frac: 0.02,
  g5_max_drop: 0.10,
  g7_min_lines_per_sec: 200,
});

const FIXED = Object.freeze({
  g4_min_ga_delta: 0.05,
  g5_min_holdout_f1_lift: 0.10,
  g6_min_coverage: 0.60,
  g6_min_precision: 0.90,
});

const SHA256_RE = /^[0-9a-f]{64}$/;
const sha256Hex = (buf) => crypto.createHash("sha256").update(buf).digest("hex");
const isSha256 = (v) => typeof v === "string" && SHA256_RE.test(v.trim().toLowerCase());
const normSha = (v) => v.trim().toLowerCase();
const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const rate = (v) => { const n = num(v); return n !== null && n >= 0 && n <= 1 ? n : null; };
const nonNegInt = (v) => (typeof v === "number" && Number.isInteger(v) && v >= 0 ? v : null);
const medianOf = (arr) => {
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};

let m;
try {
  m = JSON.parse(fs.readFileSync(metricsPath, "utf8"));
} catch (e) {
  console.error(`cannot read ${metricsPath}: ${e.message}`);
  process.exit(2);
}

const thresholdsPath =
  explicitThresholdsPath || (fs.existsSync(defaultThresholdsPath) ? defaultThresholdsPath : null);
let thresholds = { ...PROVISIONAL };
let thresholdsLocked = false;
let thresholdsSha = null;
let thresholdsPinError = null;

if (thresholdsPath) {
  const raw = fs.readFileSync(thresholdsPath);
  const parsed = JSON.parse(raw.toString("utf8"));
  thresholdsSha = sha256Hex(raw);
  for (const k of Object.keys(PROVISIONAL)) {
    if (k in parsed && parsed[k] !== null) thresholds[k] = num(parsed[k]);
  }
  const pinPath = thresholdsPath.endsWith(".json")
    ? thresholdsPath.slice(0, -5) + ".sha256"
    : thresholdsPath + ".sha256";
  if (!fs.existsSync(pinPath)) {
    thresholdsPinError = `missing pin file ${pinPath}`;
  } else {
    const token = fs.readFileSync(pinPath, "utf8").trim().split(/\s+/)[0] || "";
    if (!isSha256(token) || normSha(token) !== thresholdsSha) {
      thresholdsPinError = `hash mismatch vs ${pinPath}`;
    } else {
      thresholdsLocked = true;
    }
  }
}

function evalGate(id, name, check) {
  let ok = false;
  let detail = "missing";
  try {
    const r = check();
    ok = Boolean(r.ok);
    detail = r.detail;
  } catch (e) {
    detail = `error: ${e.message}`;
  }
  return { id, name, raw_ok: ok, status: ok ? "pass" : "red", detail };
}

const results = [];

// G0: Data integrity (unchanged)
results.push(evalGate("G0", "data integrity", () => {
  const d = m.data || {};
  const tv = nonNegInt(d.train_val_overlap);
  const tt = nonNegInt(d.train_test_overlap);
  const th = nonNegInt(d.train_holdout_overlap);
  if (tv === null || tt === null || th === null || !isSha256(d.schema_sha256)) {
    return { ok: false, detail: "overlap counts or schema_sha256 missing" };
  }
  return {
    ok: tv === 0 && tt === 0 && th === 0,
    detail: `overlap tv=${tv} tt=${tt} th=${th} schema=${normSha(d.schema_sha256).slice(0, 8)}`,
  };
}));

// G1: Harness determinism (unchanged)
results.push(evalGate("G1", "harness determinism", () => {
  const d = m.determinism || {};
  if (!isSha256(d.run_a_sha256) || !isSha256(d.run_b_sha256)) {
    return { ok: false, detail: "run_a_sha256 / run_b_sha256 missing" };
  }
  const a = normSha(d.run_a_sha256), b = normSha(d.run_b_sha256);
  return { ok: a === b, detail: a === b ? a.slice(0, 12) : `${a.slice(0, 8)} != ${b.slice(0, 8)}` };
}));

// G2: Baseline, controls & threshold lock (unchanged)
results.push(evalGate("G2", "baseline, controls & lock", () => {
  const b = m.baseline || {};
  const r = m.random_arm || {};
  const bExact = rate(b.exact), bGa = rate(b.template_ga), bNoise = rate(b.noise_spread);
  const rGa = rate(r.template_ga);
  if (bExact === null || bGa === null || bNoise === null || rGa === null) {
    return { ok: false, detail: "baseline or random_arm missing" };
  }
  if (!thresholdsLocked || !isSha256(m.thresholds_sha256) || normSha(m.thresholds_sha256) !== thresholdsSha) {
    return { ok: false, detail: `thresholds lock invalid: ${thresholdsPinError || "sha mismatch"}` };
  }
  return {
    ok: true,
    detail: `base exact=${bExact.toFixed(4)} ga=${bGa.toFixed(4)} ±${bNoise.toFixed(4)} | rand ga=${rGa.toFixed(4)} | lock=${thresholdsSha.slice(0, 8)}`,
  };
}));

// G3a: Beats baseline, all seeds (unchanged)
results.push(evalGate("G3a", "beats baseline, all seeds", () => {
  const mod = m.model || {};
  const seeds = Array.isArray(mod.exact_seeds) ? mod.exact_seeds.map(rate) : [];
  const base = rate(m.baseline && m.baseline.exact);
  const noise = rate(m.baseline && m.baseline.noise_spread);
  if (seeds.length !== 3 || seeds.some((x) => x === null) || base === null) {
    return { ok: false, detail: "need 3 exact_seeds + baseline.exact" };
  }
  const med = medianOf(seeds);
  const reportedMed = rate(mod.exact_median);
  if (reportedMed === null || Math.abs(reportedMed - med) > 1e-6) {
    return { ok: false, detail: `exact_median mismatch` };
  }
  const target = thresholds.g3a_min_exact !== null
    ? thresholds.g3a_min_exact
    : Math.min(thresholds.g3a_ceiling, base + thresholds.g3a_delta);
  const allAbove = seeds.every((x) => x >= target);
  return {
    ok: allAbove,
    detail: `seeds=${seeds.map((x) => x.toFixed(4)).join("/")} med=${med.toFixed(4)} min=${Math.min(...seeds).toFixed(4)} needs>=${target.toFixed(4)} (noise ±${(noise ?? 0).toFixed(4)})`,
  };
}));

// G3b: Beats baseline where it fails (unchanged)
results.push(evalGate("G3b", "beats baseline where it fails", () => {
  const s = m.subset || {};
  const frac = rate(s.baseline_fail_frac);
  const mo = rate(s.model_exact_on_fail);
  const ra = rate(s.random_exact_on_fail);
  if (frac === null || mo === null || ra === null) return { ok: false, detail: "subset missing" };
  if (frac < thresholds.g3b_min_subset_frac) return { ok: false, detail: "subset too small" };
  const target = Math.max(thresholds.g3b_multiplier * ra, thresholds.g3b_floor);
  return {
    ok: mo >= target,
    detail: `subset=${(frac * 100).toFixed(1)}% model=${mo.toFixed(4)} random=${ra.toFixed(4)} needs>=${target.toFixed(4)}`,
  };
}));

// G4 (v2): Grammar pays (json_valid == 1.0 AND template_ga lift >= +0.05)
results.push(evalGate("G4", "grammar pays (v2)", () => {
  const g = m.grammar || {};
  const onJv = rate(g.on_json_valid);
  const offJv = rate(g.off_json_valid);
  const onGa = rate(g.on_template_ga);
  const offGa = rate(g.off_template_ga);
  if (onJv === null || offJv === null || onGa === null || offGa === null) {
    return { ok: false, detail: "grammar json_valid / template_ga missing" };
  }
  const gaDelta = onGa - offGa;
  const ok = onJv >= 0.9999 && gaDelta >= FIXED.g4_min_ga_delta;
  return {
    ok,
    detail: `jv=${onJv.toFixed(4)} (off ${offJv.toFixed(4)}) | ga=${onGa.toFixed(4)} vs ${offGa.toFixed(4)} (delta=+${gaDelta.toFixed(4)} needs>=+${FIXED.g4_min_ga_delta.toFixed(2)})`,
  };
}));

// G5 (v2): Cross-family zero-shot transfer (holdout field_f1 >= random_holdout_field_f1 + 0.10)
results.push(evalGate("G5", "cross-family transfer (v2)", () => {
  const h = m.holdout || {};
  const hoF1 = rate(h.holdout_field_f1);
  const randHoF1 = rate(h.random_holdout_field_f1);
  if (hoF1 === null || randHoF1 === null) return { ok: false, detail: "holdout_field_f1 missing" };
  const lift = hoF1 - randHoF1;
  return {
    ok: lift >= FIXED.g5_min_holdout_f1_lift,
    detail: `holdout_f1=${hoF1.toFixed(4)} vs random=${randHoF1.toFixed(4)} (lift=+${lift.toFixed(4)} needs>=+${FIXED.g5_min_holdout_f1_lift.toFixed(2)})`,
  };
}));

// G6: Honest abstention (unchanged strict v1 threshold)
results.push(evalGate("G6", "honest abstention", () => {
  const c = m.calibration || {};
  const cov = rate(c.coverage), prec = rate(c.precision), ece = rate(c.ece);
  if (cov === null || prec === null || ece === null) return { ok: false, detail: "calibration missing" };
  const ok = cov >= FIXED.g6_min_coverage && prec >= FIXED.g6_min_precision;
  return {
    ok,
    detail: `coverage=${cov.toFixed(4)} (>=${FIXED.g6_min_coverage.toFixed(2)}) precision=${prec.toFixed(4)} (>=${FIXED.g6_min_precision.toFixed(2)}) ece=${ece.toFixed(4)}`,
  };
}));

// G7 (v2): Speed (>= 200 l/s native C++ AVX-512 VNNI binary on Linux CPU)
results.push(evalGate("G7", "speed (v2 CPU AVX512-VNNI)", () => {
  const s = m.speed || {};
  const lps = num(s.lines_per_sec);
  const bin = String(s.binary || "").trim();
  if (lps === null || lps < 0 || !bin) return { ok: false, detail: "speed or binary missing" };
  return {
    ok: lps >= thresholds.g7_min_lines_per_sec,
    detail: `${lps.toFixed(1)} l/s (needs>=${thresholds.g7_min_lines_per_sec}) via ${path.basename(bin)} (cpu_fallback=${String(s.cpu_fallback)})`,
  };
}));

// G8: Reproducible (unchanged strict v1 threshold)
results.push(evalGate("G8", "reproducible", () => {
  const r = m.reproduce || {};
  if (!isSha256(r.metrics_sha256_original) || !isSha256(r.metrics_sha256_clean_checkout)) {
    return { ok: false, detail: "original or clean-checkout sha256 missing" };
  }
  const orig = normSha(r.metrics_sha256_original), clean = normSha(r.metrics_sha256_clean_checkout);
  return { ok: orig === clean, detail: orig === clean ? clean.slice(0, 12) : `${orig.slice(0, 8)} != ${clean.slice(0, 8)}` };
}));

let firstBlocker = null;
for (const r of results) {
  if (firstBlocker) {
    if (r.status === "pass") { r.status = "red"; r.detail = `blocked by ${firstBlocker} (${r.detail})`; }
  } else if (r.status === "red") {
    firstBlocker = r.id;
  }
}

const red = results.filter((r) => r.status === "red");
const evalVersion = typeof m.eval_version === "string" && m.eval_version.trim() ? m.eval_version : null;

if (asJson) {
  console.log(JSON.stringify({ eval_version: evalVersion, blocking_gate: firstBlocker, gates: results, red: red.map((r) => r.id) }, null, 2));
} else {
  const lockTag = thresholdsPath ? `${thresholdsPath} (${thresholdsLocked ? thresholdsSha.slice(0, 8) : "UNVERIFIED"})` : "provisional";
  console.log(`eval_version ${evalVersion || "?"}  <- ${metricsPath}  [thresholds: ${lockTag}]\n`);
  for (const r of results) {
    console.log(`${r.status === "pass" ? "PASS" : "RED "}  ${r.id.padEnd(3)}  ${r.name.padEnd(29)} ${r.detail}`);
  }
  console.log(`\n${results.length - red.length}/${results.length} green${red.length ? ` — blocking: ${firstBlocker}` : " — DONE"}`);
}
process.exit(red.length ? 1 : 0);
