#!/usr/bin/env node
// eval/eval.mjs — Deterministic, zero-Python evaluation harness for logjson-24m.
// Computes json_valid, field_f1, exact, template_ga (LogPAI GA), and ece (10 bins).

import fs from "node:fs";

const EXPECTED_KEYS = ["ts", "level", "component", "event", "params"];
const VALID_LEVELS = new Set(["DEBUG", "INFO", "WARN", "ERROR", "FATAL"]);
const PARAM_KEY_RE = /^p(0|[1-9][0-9]*)$/;

export function strictValidateCanonicalJson(rawStr) {
  if (typeof rawStr !== "string") return { valid: false, obj: null };
  let obj;
  try {
    obj = JSON.parse(rawStr);
  } catch {
    return { valid: false, obj: null };
  }
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    return { valid: false, obj: null };
  }
  const keys = Object.keys(obj);
  if (keys.length !== EXPECTED_KEYS.length) return { valid: false, obj: null };
  for (let i = 0; i < EXPECTED_KEYS.length; i++) {
    if (keys[i] !== EXPECTED_KEYS[i]) return { valid: false, obj: null };
  }
  if (obj.ts !== null && typeof obj.ts !== "string") return { valid: false, obj: null };
  if (obj.level !== null && (typeof obj.level !== "string" || !VALID_LEVELS.has(obj.level))) {
    return { valid: false, obj: null };
  }
  if (obj.component !== null && typeof obj.component !== "string") return { valid: false, obj: null };
  if (typeof obj.event !== "string") return { valid: false, obj: null };
  if (!obj.params || typeof obj.params !== "object" || Array.isArray(obj.params)) {
    return { valid: false, obj: null };
  }
  for (const [k, v] of Object.entries(obj.params)) {
    if (!PARAM_KEY_RE.test(k) || typeof v !== "string") return { valid: false, obj: null };
  }
  return { valid: true, obj };
}

function recordExactMatch(gold, pred) {
  if (gold.ts !== pred.ts) return false;
  if (gold.level !== pred.level) return false;
  if (gold.component !== pred.component) return false;
  if (gold.event !== pred.event) return false;
  const gKeys = Object.keys(gold.params);
  const pKeys = Object.keys(pred.params);
  if (gKeys.length !== pKeys.length) return false;
  for (const k of gKeys) {
    if (!(k in pred.params) || gold.params[k] !== pred.params[k]) return false;
  }
  return true;
}

function toFieldMap(obj) {
  const m = new Map();
  m.set("ts", obj.ts === null ? "__NULL__" : obj.ts);
  m.set("level", obj.level === null ? "__NULL__" : obj.level);
  m.set("component", obj.component === null ? "__NULL__" : obj.component);
  m.set("event", obj.event);
  for (const [k, v] of Object.entries(obj.params)) {
    m.set(`param:${k}`, v);
  }
  return m;
}

// LogPAI Grouping Accuracy (GA): fraction of lines whose predicted template group
// matches its ground-truth template group identically (same set of line indices).
function computeTemplateGA(goldEvents, predEvents) {
  const n = goldEvents.length;
  if (n === 0) return 0;

  const goldGroups = new Map();
  const predGroups = new Map();
  for (let i = 0; i < n; i++) {
    const g = goldEvents[i];
    if (!goldGroups.has(g)) goldGroups.set(g, []);
    goldGroups.get(g).push(i);

    const p = predEvents[i];
    if (!predGroups.has(p)) predGroups.set(p, []);
    predGroups.get(p).push(i);
  }

  let matchedLines = 0;
  for (const [, pIndices] of predGroups.entries()) {
    const firstIdx = pIndices[0];
    const gKey = goldEvents[firstIdx];
    const gIndices = goldGroups.get(gKey);
    if (gIndices.length !== pIndices.length) continue;
    let same = true;
    for (let j = 0; j < pIndices.length; j++) {
      if (gIndices[j] !== pIndices[j]) {
        same = false;
        break;
      }
    }
    if (same) matchedLines += pIndices.length;
  }
  return matchedLines / n;
}

// 10 equal-width bins ECE in [0, 1]
function computeECE(confidences, exactFlags, numBins = 10) {
  const n = confidences.length;
  if (n === 0) return 0;
  const binCounts = new Array(numBins).fill(0);
  const binConfSum = new Array(numBins).fill(0);
  const binAccSum = new Array(numBins).fill(0);

  for (let i = 0; i < n; i++) {
    const c = Math.max(0, Math.min(1, confidences[i]));
    const b = Math.min(numBins - 1, Math.floor(c * numBins));
    binCounts[b]++;
    binConfSum[b] += c;
    binAccSum[b] += exactFlags[i] ? 1 : 0;
  }

  let ece = 0;
  for (let b = 0; b < numBins; b++) {
    if (binCounts[b] === 0) continue;
    const avgConf = binConfSum[b] / binCounts[b];
    const avgAcc = binAccSum[b] / binCounts[b];
    ece += (binCounts[b] / n) * Math.abs(avgAcc - avgConf);
  }
  return ece;
}

export function loadJsonl(filePath) {
  const lines = fs.readFileSync(filePath, "utf8").split("\n").filter((l) => l.trim().length > 0);
  return lines.map((l) => JSON.parse(l));
}

export function evaluatePredictions(records, predictions) {
  const n = records.length;
  if (predictions.length !== n) {
    throw new Error(`Prediction count (${predictions.length}) != record count (${n})`);
  }

  let validCount = 0;
  let exactCount = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;

  const goldEvents = new Array(n);
  const predEvents = new Array(n);
  const exactFlags = new Array(n);
  const confidences = new Array(n);

  for (let i = 0; i < n; i++) {
    const gold = records[i].target;
    const predItem = predictions[i];
    const rawJson = typeof predItem === "string" ? predItem : predItem.json;
    const conf = typeof predItem === "object" && typeof predItem.confidence === "number" ? predItem.confidence : 0.0;

    goldEvents[i] = gold.event;
    confidences[i] = conf;

    const { valid, obj } = strictValidateCanonicalJson(rawJson);
    const gMap = toFieldMap(gold);

    if (!valid) {
      exactFlags[i] = false;
      predEvents[i] = `__INVALID_${i}__`;
      fn += gMap.size;
      continue;
    }

    validCount++;
    predEvents[i] = obj.event;

    const isExact = recordExactMatch(gold, obj);
    exactFlags[i] = isExact;
    if (isExact) exactCount++;

    const pMap = toFieldMap(obj);
    for (const [k, gv] of gMap.entries()) {
      if (pMap.has(k) && pMap.get(k) === gv) tp++;
      else fn++;
    }
    for (const [k, pv] of pMap.entries()) {
      if (!gMap.has(k) || gMap.get(k) !== pv) fp++;
    }
  }

  const fieldF1 = 2 * tp + fp + fn === 0 ? 1.0 : (2 * tp) / (2 * tp + fp + fn);
  const templateGA = computeTemplateGA(goldEvents, predEvents);
  const ece = computeECE(confidences, exactFlags, 10);

  return {
    metrics: {
      json_valid: Number((validCount / n).toFixed(6)),
      field_f1: Number(fieldF1.toFixed(6)),
      exact: Number((exactCount / n).toFixed(6)),
      template_ga: Number(templateGA.toFixed(6)),
      ece: Number(ece.toFixed(6)),
    },
    exactFlags,
    confidences,
  };
}
