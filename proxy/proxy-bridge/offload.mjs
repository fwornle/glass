// proxy-bridge/offload.mjs
//
// OPT-IN OFFLOAD for a measuring passthrough: answer an easy OpenAI-wire call
// from an OpenAI-compatible endpoint the user named (a local model server, a
// team cluster) instead of the agent's own provider — and, whenever that does
// not work, forward the held original exactly as the passthrough always does.
//
// ── Why the fallback needs no account ────────────────────────────────────────
// The passthrough already holds the whole request, INCLUDING the agent's own
// credentials, before it forwards. So the fallback is not "answer with some
// account the proxy owns" (server.mjs's shims must, because they took the call
// over with a dummy key) — it is the forward that would have happened anyway.
// Offload is the only new branch.
//
// ── What decides ─────────────────────────────────────────────────────────────
// decide() walks a fixed list of gates; the first that fails keeps the call on
// its own provider, and its reason is recorded on the row (attempt_trail), so
// "why did this not move" always has an answer. The gates come from measuring a
// shared 27B cluster: an agent's first turn (20-28k tokens of system prompt and
// tools) takes 40-55 s of uncached prefill, concurrent calls queue at 4-9x, and
// the first byte arrives with the complete answer. Hence a SIZE gate, an
// IN-FLIGHT gate (a second call goes to its provider rather than queue) and a
// short TOTAL budget — an offload must never be much slower than not offloading.
//
// ── Credentials ──────────────────────────────────────────────────────────────
// The target request is built from scratch: content-type, accept and the
// target's own key. Nothing of the agent's headers is copied, so a GitHub or
// OpenAI login can never reach the target, and the target key never reaches an
// upstream (the fallback forwards the ORIGINAL headers, untouched).
//
// ── No site knowledge ────────────────────────────────────────────────────────
// No URL, model id or host is built in. The user supplies the endpoint, its
// key and which of ITS models serves each band; an unconfigured offload is off.

import { createPrefillModel } from './prefill-estimate.mjs';
import { BAND_ORDER, classifyRequest, CLASSIFIER_RUBRIC } from './prompt-classifier.mjs';
import { classifyFailure, normalizeFailureClass, serializeRoutingTrail } from './routing-trail.mjs';
import {
  createTurnBandMemory, nextSessionRecord, sessionTurn, sessionVerdict, toolsInCurrentTurn, turnBandKey,
} from './turn-band.mjs';
import { sessionHeader } from './turn-identity.mjs';
import { toolMeta } from './context-turns.mjs';
import { chatAsResponse, createResponsesStream, responsesAsChat, responsesUnsupported } from './responses-chat.mjs';

/** Share of a band's answer budget a turn's cold prefill may use; the rest is
 *  left for the answer's first tokens and the network. */
export const PREFILL_SHARE = 0.8;
/**
 * How long after the target last served a session its prompt counts as cached
 * there (vLLM prefix caching). Past this, eviction under other users' load is
 * likely enough that the next first call is judged cold again.
 */
export const WARM_TTL_MS = 15 * 60_000;

export const OFFLOAD_AGENTS = ['opencode', 'pi', 'copilot'];

/**
 * The header a passthrough puts on a call it judged and kept off the target when
 * it forwards to another router on this machine (coding's proxy, pi's provider
 * where both are installed). Both read the same shared offload settings, so the
 * second router takes the first one's answer instead of asking the target again.
 * Value: `<router>; <why>` — the skip code or failure class.
 */
export const OFFLOAD_DECIDED_HEADER = 'x-offload-decided';

/** Skip codes that say nothing about the target: offload did not apply to this call at all. */
const NOT_JUDGED = new Set(['offload_off', 'agent_not_offloadable', 'agent_off', 'no_endpoint', 'wire_unsupported', 'request_unreadable']);

/**
 * The OFFLOAD_DECIDED_HEADER value for a decision that kept the call, or '' when
 * the decision did not judge the target (another router may still apply its own).
 */
export function offloadDecidedValue(decision, router = 'glass') {
  if (!decision || decision.offload) return '';
  const why = decision.fallbackReason || decision.code || '';
  if (!why || NOT_JUDGED.has(decision.code)) return '';
  return `${router}; ${why}`;
}

export const DEFAULT_OFFLOAD = Object.freeze({
  enabled: false,
  agents: Object.freeze({ opencode: false, pi: false, copilot: false }),
  // thinking: per band, true/false sets chat_template_kwargs.enable_thinking on
  // the offloaded call; a band left out keeps the model's own default.
  // vision: the endpoint's model that also reads images (the same weights with a
  // vision encoder, as a rule on a smaller context). A turn carrying images goes
  // to it; '' = the endpoint is text-only and such a turn stays on its provider.
  target: Object.freeze({
    name: 'local', url: '', models: Object.freeze({ small: '', medium: '', high: '' }), thinking: Object.freeze({}),
    vision: Object.freeze({ model: '', maxInputTokens: 48_000, maxImages: 8 }),
  }),
  bands: Object.freeze(['small']),
  classifier: false,
  maxInputTokens: 3000,
  maxInFlight: 1,
  timeoutMs: 8000,
  // The standard model: what answers a `proxy-auto` turn the offload does not
  // demote. '' = the routing file's proxy_auto.standard_model (or the band table).
  standardModel: '',
});

const int = (v, lo, hi, dflt) => {
  const n = Number(v);
  return Number.isFinite(n) ? Math.min(hi, Math.max(lo, Math.round(n))) : dflt;
};

/** A plain object (not null, not an array). */
const isMap = (v) => v != null && typeof v === 'object' && !Array.isArray(v);

/**
 * A limit that may differ per band: a number (every band) or `{ small?, medium?,
 * high?, default? }` → `{ small, medium, high }`, each bounded. A band left out
 * takes `default`, else the scalar fallback. A large high-band prompt deserves a
 * longer wait than a title, so the size and time budgets are set per band.
 */
export function perBandLimit(v, lo, hi, dflt) {
  const base = isMap(v) ? int(v.default, lo, hi, dflt) : int(v, lo, hi, dflt);
  return Object.fromEntries(BAND_ORDER.map((b) => [b, isMap(v) && v[b] != null ? int(v[b], lo, hi, base) : base]));
}

/** A row's provider id for the target: lower-case, safe in a token_usage column. */
export function targetProviderId(name) {
  const id = String(name || '').toLowerCase().replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40);
  return id || 'local';
}

/**
 * Any partial / hand-edited / older config → the full shape, every field
 * bounded. Unknown keys are dropped, so a typo cannot switch anything on.
 */
export function normalizeOffloadConfig(raw = {}) {
  const r = raw && typeof raw === 'object' ? raw : {};
  const t = r.target && typeof r.target === 'object' ? r.target : {};
  const m = t.models && typeof t.models === 'object' ? t.models : {};
  const th = t.thinking && typeof t.thinking === 'object' && !Array.isArray(t.thinking) ? t.thinking : {};
  const v = isMap(t.vision) ? t.vision : {};
  const dv = DEFAULT_OFFLOAD.target.vision;
  // A bare http://host:port is the server's root, not its OpenAI API: the
  // compatible servers answer under /v1, and a gateway may forward anything else
  // to a backend — /models on the cluster gateway does, and fails with the
  // backend's 503 while /v1/models answers.
  const url = String(t.url || '').trim().replace(/\/+$/, '').replace(/^(https?:\/\/[^/\s]+)$/, '$1/v1');
  const agents = {};
  for (const a of OFFLOAD_AGENTS) agents[a] = r.agents?.[a] === true;
  const bands = BAND_ORDER.filter((b) => Array.isArray(r.bands) && r.bands.includes(b));
  return {
    enabled: r.enabled === true,
    agents,
    target: {
      name: String(t.name || DEFAULT_OFFLOAD.target.name).trim().slice(0, 40) || DEFAULT_OFFLOAD.target.name,
      url: /^https?:\/\/[^\s]+$/.test(url) ? url : '',
      models: Object.fromEntries(BAND_ORDER.map((b) => [b, String(m[b] || '').trim().slice(0, 200)])),
      // Only a real boolean counts: "false" or 0 from a hand edit is not a choice.
      thinking: Object.fromEntries(BAND_ORDER.filter((b) => typeof th[b] === 'boolean').map((b) => [b, th[b]])),
      vision: {
        model: String(v.model || '').trim().slice(0, 200),
        // The vision model's own input ceiling: a turn over it stays on its provider
        // even when the band's limit (maxInputTokens) would take it.
        maxInputTokens: int(v.maxInputTokens, 1000, 200_000, dv.maxInputTokens),
        maxImages: int(v.maxImages, 1, 64, dv.maxImages),
      },
    },
    bands: Array.isArray(r.bands) ? bands : [...DEFAULT_OFFLOAD.bands],
    classifier: r.classifier === true,
    // Per band: { small, medium, high }. An older file's single number applies to every band.
    maxInputTokens: perBandLimit(r.maxInputTokens, 100, 200_000, DEFAULT_OFFLOAD.maxInputTokens),
    maxInFlight: int(r.maxInFlight, 1, 16, DEFAULT_OFFLOAD.maxInFlight),
    timeoutMs: perBandLimit(r.timeoutMs, 1000, 120_000, DEFAULT_OFFLOAD.timeoutMs),
    standardModel: String(r.standardModel || '').trim().slice(0, 200),
  };
}

/**
 * The band the CALLER asked for. An intercepted agent declares no band, but its
 * request says a lot: an explicit reasoning effort, else the tier of the model it
 * picked for this call (agents choose a mini/haiku model for titles and side
 * calls themselves — that choice IS the caller's band).
 */
export function callerBand(wire, body) {
  const effort = String((wire === 'responses' ? body?.reasoning?.effort : body?.reasoning_effort) || '').toLowerCase();
  if (effort === 'minimal' || effort === 'low' || effort === 'none') return { band: 'small', source: 'caller' };
  if (effort === 'medium') return { band: 'medium', source: 'caller' };
  if (effort === 'high' || effort === 'xhigh') return { band: 'high', source: 'caller' };
  const model = String(body?.model || '').toLowerCase();
  if (/(^|[-_./])(mini|nano|haiku|flash|lite|small|tiny)([-_.]|$)/.test(model)) return { band: 'small', source: 'model' };
  if (/(^|[-_./])(opus|pro|max|ultra)([-_.]|$)|^o[13]$/.test(model)) return { band: 'high', source: 'model' };
  return { band: 'medium', source: 'model' };
}

/**
 * Characters per token of the self-hosted target's tokenizer on what agents send.
 * Measured 2026-12-18 against the cluster's own prompt_tokens: a CLAUDE.md 4.09,
 * JavaScript 3.66, YAML 3.59. 3.5 errs towards a larger estimate, so a prompt at
 * the size limit is kept rather than sent to prefill past the foreground budget.
 */
export const CHARS_PER_TOKEN = 3.5;
/** The chat template's per-message wrapping (role markers, separators). */
export const MESSAGE_OVERHEAD_TOKENS = 5;
/**
 * What one image costs as input on a vision model (a provider resizes it first, so
 * its encoded size says little). Only used for the reported estimate: a request
 * carrying images is kept off a text-only target before size is considered.
 */
export const IMAGE_TOKENS = 1600;

const isImagePart = (v) => ['image_url', 'image', 'input_image'].includes(v?.type);

/** Characters of text and number of images in a request body's messages/tools. */
function measure(v, acc, depth = 0) {
  if (depth > 64 || v == null) return acc;
  if (typeof v === 'string') { acc.chars += v.length; return acc; }
  if (typeof v === 'number' || typeof v === 'boolean') { acc.chars += String(v).length; return acc; }
  if (Array.isArray(v)) { for (const x of v) measure(x, acc, depth + 1); return acc; }
  if (typeof v === 'object') {
    // The image's payload (base64, often hundreds of KB) is not text the model reads.
    if (isImagePart(v)) { acc.images += 1; return acc; }
    for (const [k, x] of Object.entries(v)) { acc.chars += k.length; measure(x, acc, depth + 1); }
  }
  return acc;
}

/**
 * Input size of a request in the target's tokens: the text it carries (string
 * values and keys, not the JSON escaping around them) at CHARS_PER_TOKEN, plus the
 * template's per-message overhead and IMAGE_TOKENS per image. Dividing the JSON by
 * 4 counted a base64 screenshot as ~77K tokens and kept every later turn of the
 * session as "too large" (a 32K-token pi turn was estimated at ~96K).
 */
export function estimateInputTokens(body) {
  try {
    const messages = Array.isArray(body?.messages) ? body.messages : [];
    const { chars, images } = measure([messages, body?.tools ?? []], { chars: 0, images: 0 });
    return Math.ceil(chars / CHARS_PER_TOKEN) + messages.length * MESSAGE_OVERHEAD_TOKENS + images * IMAGE_TOKENS;
  } catch { return Infinity; }
}

/** How many images a request's messages carry (image_url / image / input_image parts). */
export function countImages(body) {
  try { return measure(body?.messages ?? [], { chars: 0, images: 0 }).images; } catch { return 0; }
}

/**
 * The nearest reasoning effort to ask for when a model refuses the caller's. Models
 * differ in the levels they take (Qwen 3.8: xhigh, medium and low, but not high),
 * and one that does not know a level answers 400.
 */
const NEAREST_EFFORT = Object.freeze({ high: 'xhigh', xhigh: 'high', minimal: 'low', none: 'low' });

/** What an image from an earlier turn becomes on an offloaded call. */
export const OMITTED_IMAGE_TEXT = '[image omitted: the model answering this turn reads text only]';
/** What an earlier turn's image becomes when the vision model's image limit is reached. */
export const OVER_LIMIT_IMAGE_TEXT = '[image omitted: an earlier image, left out to stay within the model\'s image limit]';

/**
 * Index of the message that starts the current turn: the last human message
 * (a user message that is not a tool result). -1 when there is none.
 */
function currentTurnStart(messages) {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === 'user' && !toolMeta(messages[i])) return i;
  }
  return -1;
}

function replaceImages(v, text = OMITTED_IMAGE_TEXT, depth = 0) {
  if (depth > 64 || v == null || typeof v !== 'object') return { v, n: 0 };
  if (isImagePart(v)) return { v: { type: 'text', text }, n: 1 };
  let n = 0;
  if (Array.isArray(v)) {
    const out = v.map((x) => { const r = replaceImages(x, text, depth + 1); n += r.n; return r.v; });
    return n ? { v: out, n } : { v, n: 0 };
  }
  const out = {};
  for (const [k, x] of Object.entries(v)) { const r = replaceImages(x, text, depth + 1); n += r.n; out[k] = r.v; }
  return n ? { v: out, n } : { v, n: 0 };
}

/**
 * Split a request's images by turn and drop the old ones.
 *
 * An image in the CURRENT turn — the human message that started it, or a tool
 * result inside its loop — is what the turn is about, so a text-only target
 * cannot answer it. An image from an EARLIER turn has been answered already;
 * keeping the whole session on the provider for it (an image stays in the
 * history for good) cost every later turn its offload. Those are replaced by
 * OMITTED_IMAGE_TEXT, so the model still sees that an image was there.
 *
 * Without a human message nothing marks a turn, and every image counts as current.
 * Returns the body unchanged (same object) when there is nothing to drop.
 */
export function stripOldImages(body, text = OMITTED_IMAGE_TEXT) {
  const messages = Array.isArray(body?.messages) ? body.messages : [];
  const start = currentTurnStart(messages);
  let current = 0;
  let omitted = 0;
  const out = messages.map((m, i) => {
    if (i >= start) {
      current += measure(m, { chars: 0, images: 0 }).images;
      return m;
    }
    const r = replaceImages(m, text);
    omitted += r.n;
    return r.v;
  });
  return { body: omitted ? { ...body, messages: out } : body, current, omitted };
}

/** What an image dropped to fit a provider's request size limit becomes. */
export const OVERSIZE_IMAGE_TEXT = "[image omitted: an earlier image, dropped to keep the request under the provider's size limit]";

/**
 * The most bytes GitHub Copilot's API accepts in one request: 5 MiB. Measured
 * against the API (5,240,000 bytes pass, 5,250,000 get 413 "Request Entity Too
 * Large"). A session that reads screenshots back passes it after a dozen or so,
 * and from then on every turn fails.
 */
export const COPILOT_MAX_REQUEST_BYTES = 5 * 1024 * 1024;

const jsonBytes = (v) => Buffer.byteLength(JSON.stringify(v), 'utf8');

/**
 * Drop images, oldest first, until the request's messages and tools fit in maxBytes.
 *
 * An image the model has answered already (one before its last reply) is replaced
 * by OVERSIZE_IMAGE_TEXT, so the model still sees that one was there. Images after
 * its last reply — the screenshot it asked for and has not seen yet — are never
 * dropped; when those alone are over the limit the request goes out as it is and
 * the provider's own error says so. `maxBytes` = 0 drops every image it may.
 *
 * Returns the body unchanged (same object) when it already fits or nothing can go.
 */
export function fitImagesToSize(body, maxBytes) {
  const messages = Array.isArray(body?.messages) ? body.messages : [];
  // What goes on the wire is the messages and tools; the other fields are a few bytes.
  let bytes;
  try { bytes = jsonBytes([messages, body?.tools ?? null]); } catch { return { body, omitted: 0, bytes: 0 }; }
  if (bytes <= maxBytes) return { body, omitted: 0, bytes };
  let lastReply = -1;
  for (let i = messages.length - 1; i >= 0; i -= 1) if (messages[i]?.role === 'assistant') { lastReply = i; break; }
  const out = messages.slice();
  let omitted = 0;
  for (let i = 0; i < lastReply && bytes > maxBytes; i += 1) {
    const r = replaceImages(out[i], OVERSIZE_IMAGE_TEXT);
    if (!r.n) continue;
    bytes -= jsonBytes(out[i]) - jsonBytes(r.v);
    out[i] = r.v;
    omitted += r.n;
  }
  return { body: omitted ? { ...body, messages: out } : body, omitted, bytes };
}

/**
 * The models a gateway's /v1/models listing marks `loaded: false`: listed, but the
 * backend behind them is not serving (a request to one waits out its whole budget).
 * A listing without the flag — a plain vLLM or llama.cpp server — marks none.
 */
export function unloadedModelIds(listing) {
  const data = Array.isArray(listing?.data) ? listing.data : [];
  return data.filter((d) => d && d.loaded === false && d.id).map((d) => String(d.id));
}

/**
 * Reachability of the target, probed in the background so a dead endpoint
 * costs no call a timeout. Unreachable = out of every decision.
 */
/**
 * The server's own /health, next to the OpenAI base URL: `http://h:8000/v1` → `http://h:8000/health`.
 * A gateway's /health speaks for the model server behind it; /v1/models may be a fixed list.
 */
export function healthUrlOf(url) {
  return `${String(url).replace(/\/+$/, '').replace(/\/v\d+$/, '')}/health`;
}

/**
 * How many servers behind a router serve each model, or null when the endpoint is
 * a single server. vLLM's production-stack router lists its live servers at
 * /engines, next to /v1, one entry per server (and per model a server has):
 * `[{engine_id, serving_models: [...]}]`. A server that fails the router's health
 * check is not in it. Anything else — 404, another shape — is no router.
 */
export async function serversPerModel({ fetch, url, headers = {}, timeoutMs = 5000 }) {
  try {
    const r = await fetch(`${String(url).replace(/\/+$/, '').replace(/\/v\d+$/, '')}/engines`, { headers, signal: AbortSignal.timeout(timeoutMs) });
    if (!r.ok) { await r.body?.cancel(); return null; }
    const engines = await r.json();
    if (!Array.isArray(engines) || !engines.every((e) => Array.isArray(e?.serving_models))) return null;
    const out = {};
    for (const e of engines) for (const m of new Set(e.serving_models.map(String))) out[m] = (out[m] || 0) + 1;
    return out;
  } catch { return null; }
}

/**
 * Is the endpoint usable: it lists models AND its /health says it can serve. A listing
 * alone passes a gateway whose model server is down (it answers /v1/models from a fixed
 * list while every call returns 503). An endpoint without /health (404/405) is judged by
 * its listing alone.
 */
export function createTargetHealth({ fetch, getConfig, getKey = () => '', intervalMs = 60_000, now = Date.now, setTimer = setInterval, clearTimer = clearInterval }) {
  const state = { url: '', reachable: false, checkedAt: 0, latencyMs: 0, models: [], unloaded: [], servers: null, error: 'not checked yet' };
  let timer = null;
  async function probe() {
    const cfg = getConfig();
    const url = cfg.target.url;
    if (!url) {
      Object.assign(state, { url: '', reachable: false, checkedAt: now(), latencyMs: 0, models: [], unloaded: [], servers: null, error: 'no endpoint configured' });
      return state;
    }
    const t0 = now();
    try {
      const key = getKey();
      const r = await fetch(`${url}/models`, {
        headers: key ? { authorization: `Bearer ${key}` } : {},
        signal: AbortSignal.timeout(5000),
      });
      if (!r.ok) {
        if (r.status === 401 || r.status === 403) throw new Error(`HTTP ${r.status} — key missing or rejected`);
        // The endpoint's own words ("backend unavailable: Connection refused")
        // tell a server that is down from an address that is wrong.
        const body = await r.json().catch(() => null);
        const said = body?.error?.message || body?.error || body?.message;
        throw new Error(`HTTP ${r.status}${typeof said === 'string' && said ? ` — ${said}` : ''}`);
      }
      const j = await r.json().catch(() => ({}));
      const models = Array.isArray(j?.data) ? j.data.map((d) => String(d?.id || '')).filter(Boolean) : [];
      const h = await fetch(healthUrlOf(url), {
        headers: key ? { authorization: `Bearer ${key}` } : {},
        signal: AbortSignal.timeout(5000),
      });
      if (!h.ok && h.status !== 404 && h.status !== 405) {
        const body = await h.json().catch(() => null);
        const said = body?.error?.message || body?.error || body?.message || body?.status;
        throw new Error(`lists models, but /health answers HTTP ${h.status}${typeof said === 'string' && said ? ` — ${said}` : ''}`);
      }
      const latencyMs = now() - t0;
      const servers = await serversPerModel({ fetch, url, headers: key ? { authorization: `Bearer ${key}` } : {} });
      // The router's own /health is fine with nothing behind it.
      if (servers && !Object.keys(servers).length) throw new Error('the router answers, but no model server behind it is up');
      Object.assign(state, { url, reachable: true, checkedAt: now(), latencyMs, models, unloaded: unloadedModelIds(j), servers, error: '' });
    } catch (err) {
      Object.assign(state, { url, reachable: false, checkedAt: now(), latencyMs: now() - t0, models: [], unloaded: [], servers: null, error: String(err?.message || err).slice(0, 200) });
    }
    return state;
  }
  return {
    state,
    probe,
    start() { if (!timer) { timer = setTimer(() => { probe().catch(() => {}); }, intervalMs); timer?.unref?.(); } probe().catch(() => {}); },
    stop() { if (timer) clearTimer(timer); timer = null; },
    /** Reachable for THIS config's endpoint (a just-edited URL is unknown until probed). */
    usable(cfg) { return state.reachable && state.url === cfg.target.url; },
    /** The endpoint says `model` is not up: listed as not loaded (a call would hang), or on no server behind the router. */
    unloaded(cfg, model) {
      return state.url === cfg.target.url && ((state.unloaded || []).includes(model) || Boolean(state.servers && !state.servers[model]));
    },
    /** How many servers behind the endpoint's router serve `model`; null without a router. */
    servers(cfg, model) { return state.url === cfg.target.url && state.servers ? state.servers[model] || 0 : null; },
  };
}

/** Stage-2 classifier on the target itself: the same rubric coding's proxy sends. */
export function targetVerdictFn({ fetch, cfg, key, timeoutMs = 4000 }) {
  const model = cfg.target.models.small;
  if (!model) return null;
  return async (text) => {
    const r = await fetch(`${cfg.target.url}/chat/completions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', ...(key ? { authorization: `Bearer ${key}` } : {}) },
      body: JSON.stringify({
        model,
        messages: [{ role: 'system', content: CLASSIFIER_RUBRIC }, { role: 'user', content: text }],
        max_tokens: 3,
        temperature: 0,
        chat_template_kwargs: { enable_thinking: false },
      }),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!r.ok) throw new Error(`classifier HTTP ${r.status}`);
    const j = await r.json();
    return j?.choices?.[0]?.message?.content || '';
  };
}

/**
 * The failure class of a local-endpoint failure — the chain's vocabulary
 * (routing-trail FAILURE_CLASSES), with the HTTP answer as context so a busy
 * endpoint reads `overloaded` rather than down. The endpoint is self-hosted: a 429
 * there is load, not a spent quota. A timeout is `timeout`; a failed connection
 * (no status) is `network_error`; an answer no class covers is `error`.
 *
 * @param {{status?: number, body?: string, retryAfter?: string, message?: string, timedOut?: boolean}} f
 * @returns {string}
 */
export function classifyLocalFailure({ status = 0, body = '', retryAfter = '', message = '', timedOut = false } = {}) {
  if (timedOut) return 'timeout';
  if (!status) return classifyFailure(message) || 'network_error';
  return normalizeFailureClass(classifyFailure(`HTTP ${status} ${message}`, { status, retryAfter, body, selfHosted: true }));
}

/**
 * The offloader one daemon holds. getConfig() is read per call, so a change made
 * in the UI applies to the next call with no restart.
 *
 * ── A turn is decided once ───────────────────────────────────────────────────
 * The band is judged at a turn's FIRST call, from the human's words, and held
 * in `turnBands` (turn-band.mjs) for the rest of the turn. A call inside the
 * tool loop never re-judges: if the first call was offloaded, the loop call
 * inherits its band (bandSource 'turn') and stays on the target, where the
 * conversation's KV cache already is; if the first call stayed on the provider,
 * so does the loop. Every later gate — band, model, size, in-flight — still
 * applies to the loop call, because those are facts about THIS call.
 *
 * Before this, every loop call was kept with `turn carries tool results`, so an
 * offloaded turn moved to the cloud at its first tool result, after the target
 * had paid the full prefill for it.
 *
 * ── A session is promoted once ───────────────────────────────────────────────
 * The same holds one level up, in `sessionBands`: once a session has had a turn
 * at an offloaded band, a later turn judged above it promotes the session, and
 * every turn after that stays on the provider without being judged (band
 * source 'session'). The session stops alternating between two caches.
 */
export function createOffloader({
  fetch, getConfig, getKey = () => '', health, now = Date.now,
  turnBands = createTurnBandMemory({ now }),
  sessionBands = createTurnBandMemory({ now, ttlMs: 2 * 60 * 60_000 }),
  lastTurns = createTurnBandMemory({ now }),
  warmPrompts = createTurnBandMemory({ now, ttlMs: WARM_TTL_MS }),
  prefill = createPrefillModel(),
}) {
  let inFlight = 0;
  // Per conversation: an agent's side calls (a title, a summary) run in the same
  // session and must not replace what the target holds of the main conversation.
  const warmKey = (session, conv) => (session && conv ? `${session}|${conv}` : '');
  const inFlightOf = new Map(); // model → calls open on it
  const refusedEfforts = new Set(); // `${url} ${model} ${effort}` the target answered 400 to
  const counters = { offloaded: 0, fellBack: 0, classified: 0, downgraded: 0, inherited: 0, promoted: 0, tooSlow: 0 };

  /**
   * @returns {Promise<{offload: boolean, code: string, fallbackReason: string, reason: string, band: string, bandSource: string, model?: string, classifier?: string, estTokens?: number}>}
   *   `code` names the policy gate that kept the call (routing-trail SKIP_CODES); when local was
   *   the intended target and cannot serve, `code` is '' and `fallbackReason` is a failure class.
   */
  async function decide({ agent, wire, body, taskId = '' }) {
    const cfg = normalizeOffloadConfig(getConfig());
    // `code` is a skip code (routing-trail SKIP_CODES: kept by policy, not a failure);
    // a call local was meant to serve and cannot is kept with a failure class instead.
    const keep = (code, reason, extra = {}) => ({ offload: false, code, reason, band: '', bandSource: '', fallbackReason: '', ...extra });
    const fallback = (failureClass, reason, extra = {}) => keep('', reason, { ...extra, fallbackReason: failureClass });
    if (!cfg.enabled) return keep('offload_off', 'offload off');
    if (!OFFLOAD_AGENTS.includes(agent)) return keep('agent_not_offloadable', `${agent || 'this agent'} is not offloadable`);
    if (!cfg.agents[agent]) return keep('agent_off', `offload off for ${agent}`);
    if (!cfg.target.url) return keep('no_endpoint', 'no endpoint configured');
    if (wire === 'responses') {
      const what = responsesUnsupported(body);
      if (what) return keep('wire_unsupported', `Responses API call with ${what}, which chat/completions has no form for`);
      body = body && responsesAsChat(body);
      wire = 'chat';
    }
    if (!body || !Array.isArray(body.messages)) return keep('request_unreadable', 'request not readable');

    // The turn's first call records what it got, offloaded or kept, so its loop
    // calls can follow it. A loop call records nothing: it did not decide.
    const turnKey = turnBandKey(body.messages, agent);
    const inLoop = toolsInCurrentTurn(body.messages);
    // The agent session's latest first call, for a loop whose own first call was
    // never seen under its key: after the agent compacts its context mid-loop, the
    // conversation (and so the turn key) is new, but the loop and the session are not.
    const lastKey = taskId ? `${agent}:${taskId}` : '';
    // The conversation, without the turn: a compaction starts a new one, and its
    // prompt shares no prefix with what the target cached before.
    const convKey = turnKey ? turnKey.slice(0, turnKey.lastIndexOf(':')) : '';
    const finish = (result) => {
      if (!inLoop) {
        const record = {
          offloaded: result.offload, band: result.band, bandSource: result.bandSource, reason: result.reason,
          fallbackReason: result.fallbackReason,
        };
        turnBands.remember(turnKey, record);
        lastTurns.remember(lastKey, record);
      }
      return { ...result, turnKey, sessionKey: lastKey, convKey };
    };

    // A down endpoint keeps every call on the provider, but only a call that would have gone local is a fallback.
    const down = !health.usable(cfg);

    // A turn's first call in a promoted session is not judged at all.
    const { sessionKey, turn: turnIndex } = inLoop ? { sessionKey: '', turn: 0 } : sessionTurn(body.messages, agent);
    const session = sessionKey ? sessionBands.recall(sessionKey) : undefined;
    const promoted = sessionVerdict(session, turnIndex);
    if (promoted) {
      return finish(keep('session_promoted', `session promoted to the provider at turn ${promoted.since} (band ${promoted.band})`, {
        band: promoted.band, bandSource: 'session',
      }));
    }

    let turn = null;
    if (inLoop) {
      turn = turnBands.recall(turnKey) || lastTurns.recall(lastKey);
      if (!turn) return finish(keep('turn_unknown', 'turn carries tool results — its first call was not seen'));
      // A loop call follows its turn's first call, so it inherits that call's fallback reason.
      if (!turn.offloaded) {
        return finish(keep('turn_kept', `turn carries tool results — its first call stayed on the provider (${turn.reason || 'kept'})`, {
          fallbackReason: turn.fallbackReason || '',
        }));
      }
    }

    const declared = callerBand(wire, body);
    let { band } = declared;
    let bandSource = declared.source;
    let classifier = '';
    if (turn) {
      // Inside the loop of an offloaded turn: its first call's band, unjudged.
      band = turn.band;
      bandSource = 'turn';
      if (!down) counters.inherited += 1;
    } else if (cfg.classifier && !down) {
      counters.classified += 1;
      const verdict = await classifyRequest({
        enabled: true,
        bandSource: 'caller',
        declaredBand: band,
        messages: body.messages,
        inputTokens: estimateInputTokens(body),
        allowedBands: cfg.bands.length ? cfg.bands : ['small'],
        verdictFn: targetVerdictFn({ fetch, cfg, key: getKey() }),
      });
      classifier = verdict.detail;
      if (verdict.changed) { band = verdict.band; bandSource = 'classifier'; counters.downgraded += 1; }
    }
    const decided = { band, bandSource, classifier };
    // A down endpoint cannot be asked, and a decision taken without it must not move the session's record.
    if (sessionKey && !down) {
      const next = nextSessionRecord(session, { turn: turnIndex, band, offloadable: cfg.bands.includes(band) });
      if (next) {
        if (next.promoted) counters.promoted += 1;
        sessionBands.remember(sessionKey, next);
      }
    }
    if (!cfg.bands.includes(band)) return finish(keep('band_not_offloaded', `band ${band} not offloaded`, decided));
    // Images. A text model answers 400 "At most 0 image(s)", so a turn whose CURRENT
    // part carries images goes to the endpoint's vision model, or stays on its
    // provider when there is none. Images from earlier turns have been answered: a
    // text model gets them as a line of text (stripOldImages), so one screenshot
    // does not pin the session; the vision model keeps them while the image limit
    // allows, and past it drops them, never the current turn's.
    const stripped = stripOldImages(body);
    const vision = cfg.target.vision;
    let model = cfg.target.models[band];
    let maxTokens = cfg.maxInputTokens[band];
    let sentBody = stripped.body;
    let imagesOmitted = stripped.omitted;
    if (stripped.current > 0) {
      if (!vision.model) {
        return finish(keep('has_images', `this turn carries ${stripped.current} image(s); ${cfg.target.name} has no image model and takes text only`, decided));
      }
      if (stripped.current > vision.maxImages) {
        return finish(keep('too_many_images', `this turn carries ${stripped.current} images; ${vision.model} takes up to ${vision.maxImages}`, decided));
      }
      model = vision.model;
      maxTokens = Math.min(maxTokens, vision.maxInputTokens);
      decided.vision = true;
      if (stripped.current + stripped.omitted <= vision.maxImages) {
        sentBody = body;
        imagesOmitted = 0;
      } else {
        sentBody = stripOldImages(body, OVER_LIMIT_IMAGE_TEXT).body;
      }
    }
    if (!model) return finish(keep('no_model', `no ${cfg.target.name} model chosen for ${band}`, decided));
    const estTokens = estimateInputTokens(sentBody);
    if (estTokens > maxTokens) {
      return finish(keep('too_large', `~${estTokens} input tokens > ${maxTokens} (${decided.vision ? `${model}, images` : band})`, { ...decided, estTokens }));
    }
    decided.imagesOmitted = imagesOmitted;
    // A turn's first call is a cold prefill on the target (a loop call reuses the
    // turn's KV cache). One that cannot reach its first byte within the band's
    // budget would only wait the budget out and be forwarded anyway: keep it now.
    // A margin of a fifth leaves the answer's first tokens and the network room:
    // prefill must fit PREFILL_SHARE of the budget, and the sentence says so.
    // The part of the prompt the target already holds: the last prompt it served for
    // this session, when this one extends it (same conversation, not shorter).
    const warm = warmPrompts.recall(warmKey(lastKey, convKey));
    // Per model: the vision model's cache holds nothing of what the text model served.
    const cachedTokens = warm && convKey && warm.conv === convKey && (warm.model ?? model) === model
      && now() - warm.servedAt <= WARM_TTL_MS && estTokens >= warm.tokens ? warm.tokens : 0;
    decided.cachedTokens = cachedTokens;
    if (!inLoop && !down) {
      const budget = cfg.timeoutMs[band];
      const prefillMs = prefill.estimateMs(estTokens, cachedTokens);
      const limitMs = budget * PREFILL_SHARE;
      if (prefillMs > limitMs) {
        counters.tooSlow += 1;
        return finish(keep('too_slow', `~${estTokens} input tokens${cachedTokens ? ` (~${cachedTokens} cached on ${cfg.target.name})` : ''} need ~${(prefillMs / 1000).toFixed(0)} s of prefill on ${cfg.target.name}; limit ${(limitMs / 1000).toFixed(0)} s (${Math.round(PREFILL_SHARE * 100)}% of the ${(budget / 1000).toFixed(0)} s ${band} budget)`, { ...decided, estTokens, prefillMs: Math.round(prefillMs), prefillLimitMs: Math.round(limitMs) }));
      }
    }
    // Down: the class of the health probe's own failure (refused → network_error, …).
    if (down) {
      const why = health.state?.error || 'not reachable';
      return finish(fallback(classifyLocalFailure({ message: why }), `${cfg.target.name} not reachable`, { ...decided, estTokens }));
    }
    // The gateway lists the model but says its backend is not serving: a call would
    // wait out the whole budget, then go to the provider anyway.
    if (health.unloaded?.(cfg, model)) {
      return finish(fallback('provider_unavailable', `${model} is not loaded on ${cfg.target.name}`, { ...decided, estTokens }));
    }
    // maxInFlight is per server. Behind a router the calls of a model spread over the
    // servers that have it; a single server takes the calls of all its models.
    const servers = health.servers?.(cfg, model) ?? null;
    const open = servers === null ? inFlight : inFlightOf.get(model) || 0;
    if (open >= cfg.maxInFlight * Math.max(1, servers ?? 1)) {
      return finish(fallback('overloaded', `${cfg.target.name} busy (${open} in flight${servers > 1 ? ` on ${servers} servers` : ''})`, { ...decided, estTokens }));
    }
    return finish({ offload: true, code: '', fallbackReason: '', reason: '', ...decided, model, estTokens });
  }

  /**
   * A turn's first call whose first streamed chunk arrived teaches the prefill model (a loop
   * call hit the cache; a non-streamed answer's time includes the whole decode).
   */
  function learnServed(decision, ms) {
    if (decision.bandSource !== 'turn') prefill.observe(decision.estTokens, ms, decision.cachedTokens || 0);
  }

  /** The target now holds this prompt: the session's next first call extends it. */
  function rememberWarm(decision) {
    if (decision.sessionKey && decision.convKey && decision.estTokens > 0) {
      warmPrompts.remember(warmKey(decision.sessionKey, decision.convKey), { conv: decision.convKey, tokens: decision.estTokens, model: decision.model, servedAt: now() });
    }
  }

  /**
   * Try the target. Resolves {served: true} once the answer is streaming to the
   * client, or {served: false, error, ms} with nothing written to `res` — the
   * caller then forwards the held original.
   *
   * The budget covers headers AND the first body chunk: the target may send
   * headers at once and the answer only when it is complete, and "before the
   * first byte reaches the agent" is the last moment a fallback is invisible.
   */
  async function serve({ res, wire = 'chat', body: request, decision, onChunk, onBody }) {
    // The target speaks chat/completions; a Responses call is translated both ways.
    // onChunk / onBody get the target's own bytes.
    const responses = wire === 'responses';
    const body = responses ? responsesAsChat(request) : request;
    const translate = responses ? createResponsesStream(request) : null;
    const cfg = normalizeOffloadConfig(getConfig());
    const key = getKey();
    const t0 = now();
    const ctl = new AbortController();
    // The band's budget; a decision without a band (none is made without one) takes the largest.
    const budget = cfg.timeoutMs[decision.band] ?? Math.max(...Object.values(cfg.timeoutMs));
    const timer = setTimeout(() => ctl.abort(new Error(`no answer within ${budget} ms`)), budget);
    inFlight += 1;
    inFlightOf.set(decision.model, (inFlightOf.get(decision.model) || 0) + 1);
    let reader = null;
    try {
      // The body the decision checked: without its earlier turns' images for a text
      // model, with them up to the image limit for the vision model.
      const sent = decision.imagesOmitted > 0
        ? stripOldImages(body, decision.vision ? OVER_LIMIT_IMAGE_TEXT : OMITTED_IMAGE_TEXT).body
        : body;
      const out = { ...sent, model: decision.model };
      // A reasoning model (qwen3.8-27b) thinks by default, and on a short
      // foreground prompt the thinking IS the latency: measured on the cluster
      // 2026-12-18, thinking off answers a short prompt in ~0.2 s. The band's
      // setting wins over the agent's for enable_thinking only; anything else
      // the agent put in chat_template_kwargs travels unchanged.
      const think = cfg.target.thinking[decision.band];
      if (typeof think === 'boolean') {
        const sent = body.chat_template_kwargs && typeof body.chat_template_kwargs === 'object' && !Array.isArray(body.chat_template_kwargs)
          ? body.chat_template_kwargs : {};
        out.chat_template_kwargs = { ...sent, enable_thinking: think };
      }
      if (out.stream === true) out.stream_options = { ...(out.stream_options || {}), include_usage: true };
      const effort = out.reasoning_effort;
      const effortKey = `${cfg.target.url} ${out.model} ${effort}`;
      if (NEAREST_EFFORT[effort] && refusedEfforts.has(effortKey)) out.reasoning_effort = NEAREST_EFFORT[effort];
      const ask = () => fetch(`${cfg.target.url}/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          accept: out.stream === true ? 'text/event-stream' : 'application/json',
          ...(key ? { authorization: `Bearer ${key}` } : {}),
          ...sessionHeader(decision.convKey),
        },
        body: JSON.stringify(out),
        signal: ctl.signal,
      });
      let r = await ask();
      let detail = r.ok ? '' : await r.text().catch(() => '');
      if (r.status === 400 && NEAREST_EFFORT[effort] && out.reasoning_effort === effort && /reasoning[ _]effort/i.test(detail)) {
        refusedEfforts.add(effortKey);
        out.reasoning_effort = NEAREST_EFFORT[effort];
        r = await ask();
        detail = r.ok ? '' : await r.text().catch(() => '');
      }
      if (!r.ok) {
        const failure = new Error(`HTTP ${r.status}${detail ? `: ${detail.slice(0, 120)}` : ''}`);
        failure.failureClass = classifyLocalFailure({ status: r.status, body: detail, retryAfter: r.headers.get('retry-after') || '', message: detail.slice(0, 200) });
        throw failure;
      }
      const isSse = (r.headers.get('content-type') || '').includes('text/event-stream');
      if (!isSse) {
        const buf = Buffer.from(await r.arrayBuffer());
        const answer = responses ? JSON.stringify(chatAsResponse(JSON.parse(buf.toString('utf8')), request)) : buf;
        clearTimeout(timer);
        res.writeHead(200, { 'content-type': r.headers.get('content-type') || 'application/json' });
        res.end(answer);
        onBody(buf);
        counters.offloaded += 1;
        rememberWarm(decision);
        return { served: true, isSse: false, ms: now() - t0 };
      }
      reader = r.body.getReader();
      const first = await reader.read();
      clearTimeout(timer);
      learnServed(decision, now() - t0);
      rememberWarm(decision);
      res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache' });
      counters.offloaded += 1;
      // From here on the agent has bytes: an error is the agent's to see, never a retry.
      const pass = (value) => {
        const sent = translate ? translate.push(value) : Buffer.from(value);
        if (sent.length) res.write(sent);
        onChunk(value);
      };
      if (!first.done) pass(first.value);
      try {
        for (let c = first; !c.done;) {
          c = await reader.read();
          if (c.done) break;
          pass(c.value);
        }
      } finally {
        res.end(translate ? translate.end() : undefined);
      }
      return { served: true, isSse: true, ms: now() - t0 };
    } catch (err) {
      clearTimeout(timer);
      // cancel() returns a promise; after an abort it rejects with the abort
      // reason, and left unhandled that rejection exits the process (glass
      // daemon crash 2026-12-19: "no answer within 20000 ms").
      reader?.cancel().catch(() => { /* already closed or errored */ });
      counters.fellBack += 1;
      const msg = ctl.signal.aborted ? String(ctl.signal.reason?.message || 'timeout') : String(err?.message || err);
      // No status means the connection itself failed (refused, reset, DNS).
      const fallbackReason = err?.failureClass || classifyLocalFailure({ timedOut: ctl.signal.aborted, message: msg });
      // A call judged warm that timed out says the cache was gone, not that the target
      // is slow: forget the session's cached prompt and learn nothing about speed.
      if (decision.cachedTokens > 0) warmPrompts.remember(warmKey(decision.sessionKey, decision.convKey), { conv: '', tokens: 0, servedAt: 0 });
      else if (ctl.signal.aborted && decision.bandSource !== 'turn') prefill.observeTimeout(decision.estTokens, budget);
      // The call is going to the provider after all, so the rest of the turn
      // follows it there rather than retrying a target that just failed and
      // splitting the loop across two caches.
      if (decision.turnKey) {
        turnBands.remember(decision.turnKey, {
          offloaded: false, band: decision.band, bandSource: decision.bandSource,
          reason: `${cfg.target.name} failed: ${msg.slice(0, 120)}`, fallbackReason,
        });
      }
      return { served: false, error: msg.slice(0, 200), ms: now() - t0, fallbackReason };
    } finally {
      inFlight -= 1;
      inFlightOf.set(decision.model, inFlightOf.get(decision.model) - 1);
    }
  }

  return { decide, serve, counters, turnBands, sessionBands, prefill, inFlight: () => inFlight };
}

/**
 * The routing columns for a call that went through decide(). Telemetry rides in the
 * trail: `target` is who served the call, `fallbackReason` is set when local was a
 * candidate and did not serve it.
 */
export function offloadRowFields({ agent, cfg, decision, outcome, fromProvider }) {
  const target = targetProviderId(cfg.target.name);
  if (decision.offload && outcome?.served) {
    return {
      provider: target,
      route_key: `fg-chat/${agent}`, route_band: decision.band, band_source: decision.bandSource,
      offloaded_from: fromProvider,
      attempt_trail: serializeRoutingTrail({ target: 'local', imagesOmitted: decision.imagesOmitted || 0 }),
    };
  }
  const trail = decision.offload
    ? serializeRoutingTrail({
      // The class, never the endpoint's message: a message can echo request content
      // into the DB (the same rule as the chain's attempts in server.mjs).
      attempts: [{ provider: target, model: decision.model, error: normalizeFailureClass(outcome?.fallbackReason), ms: outcome?.ms }],
      target: 'cloud', fallbackReason: normalizeFailureClass(outcome?.fallbackReason),
    })
    : serializeRoutingTrail({
      offloadSkipped: decision.reason, classifier: decision.classifier || '',
      target: 'cloud', skipCode: decision.code, fallbackReason: decision.fallbackReason,
    });
  return {
    route_key: `fg-chat/${agent}`, route_band: decision.band || '', band_source: decision.bandSource || '',
    offloaded_from: '', attempt_trail: trail,
  };
}
