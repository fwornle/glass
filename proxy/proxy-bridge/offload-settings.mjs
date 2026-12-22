// proxy-bridge/offload-settings.mjs — THIS MACHINE's offload settings: one file
// that every tool on the machine which offloads reads and writes, so a change
// made in glass is the setting coding's proxy runs with, and the other way round.
//
//   <dir>/offload.json   normalizeOffloadConfig's shape (offload.mjs): on/off, the
//                        endpoint, a model and a thinking switch per band, which
//                        bands go, per-band size and time limits, calls at once,
//                        and glass's own agent picks and classifier
//   <dir>/.env           the endpoint's key: CLUSTER_OPS_KEY for a cluster gateway,
//                        OFFLOAD_KEY for any other endpoint
//
//   <dir> = $LLM_OFFLOAD_HOME, else $XDG_CONFIG_HOME/llm-offload, else
//           ~/.config/llm-offload — a neutral place: neither tool owns it, and
//           either one works installed alone.
//
// Read per call through an mtime check, so a save from either UI (or a hand
// edit) applies to the next call of both, with no restart. Both files are
// owner-only; a key file other users can read is refused rather than used.
//
// Who applies what: glass's passthrough takes the file as it is (offload.mjs);
// coding's proxy lays it over its routing config for the cluster target
// (routing-config.mjs applySharedOffload), where it wins over the team file and
// llm-routing.machine.yaml for exactly these settings.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { normalizeOffloadConfig } from './offload.mjs';

export const OFFLOAD_SETTINGS_FILE = 'offload.json';
export const OFFLOAD_KEY_NAMES = Object.freeze({ ops: 'CLUSTER_OPS_KEY', offload: 'OFFLOAD_KEY' });

/** The settings directory: $LLM_OFFLOAD_HOME, else $XDG_CONFIG_HOME/llm-offload, else ~/.config/llm-offload. */
export function offloadSettingsDir(env = process.env, home = os.homedir()) {
  if (env.LLM_OFFLOAD_HOME) return env.LLM_OFFLOAD_HOME;
  const config = env.XDG_CONFIG_HOME || path.join(home, '.config');
  return path.join(config, 'llm-offload');
}

// ── .env ─────────────────────────────────────────────────────────────────────

const LINE = /^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/;

/** `NAME=value` pairs of a .env text; quotes around a value are dropped. */
export function parseEnv(text) {
  const out = {};
  for (const line of String(text || '').split(/\r?\n/)) {
    if (/^\s*#/.test(line)) continue;
    const m = LINE.exec(line);
    if (!m) continue;
    let v = m[2].trim();
    if (/^(['"]).*\1$/.test(v)) v = v.slice(1, -1);
    out[m[1]] = v;
  }
  return out;
}

/** `text` with `name` set to `value` in place, appended when absent, removed when value is ''. */
export function setEnvLine(text, name, value) {
  const lines = String(text || '').split(/\r?\n/);
  if (lines.length && lines[lines.length - 1] === '') lines.pop();
  const at = lines.findIndex((l) => !/^\s*#/.test(l) && LINE.exec(l)?.[1] === name);
  if (!value) { if (at >= 0) lines.splice(at, 1); } else if (at >= 0) lines[at] = `${name}=${value}`; else lines.push(`${name}=${value}`);
  return lines.length ? `${lines.join('\n')}\n` : '';
}

// ── Merge ────────────────────────────────────────────────────────────────────

const isMap = (v) => v != null && typeof v === 'object' && !Array.isArray(v);

/** A per-band limit edit over the current one: a number sets every band, a map only its bands. */
function mergeLimit(cur, edit) {
  if (edit === undefined) return cur;
  if (isMap(edit)) return { ...cur, ...edit };
  return edit;
}

/**
 * `cur` with a partial change applied — a UI sends only what it edits.
 * agents, target.models, target.thinking, target.vision and the per-band limits merge per key;
 * a band's thinking set to null goes back to the model's default (the
 * normaliser keeps only booleans).
 */
export function mergeOffloadPatch(cur, patch) {
  const c = normalizeOffloadConfig(cur);
  const p = isMap(patch) ? patch : {};
  return normalizeOffloadConfig({
    ...c,
    ...p,
    agents: { ...c.agents, ...(isMap(p.agents) ? p.agents : {}) },
    target: {
      ...c.target,
      ...(isMap(p.target) ? p.target : {}),
      models: { ...c.target.models, ...(isMap(p.target?.models) ? p.target.models : {}) },
      thinking: { ...c.target.thinking, ...(isMap(p.target?.thinking) ? p.target.thinking : {}) },
      vision: { ...c.target.vision, ...(isMap(p.target?.vision) ? p.target.vision : {}) },
    },
    maxInputTokens: mergeLimit(c.maxInputTokens, p.maxInputTokens),
    timeoutMs: mergeLimit(c.timeoutMs, p.timeoutMs),
  });
}

// ── Store ────────────────────────────────────────────────────────────────────

/**
 * The store over `dir`. `platform` decides whether POSIX mode bits are checked
 * (Windows has none).
 */
export function createOffloadSettings({ dir = offloadSettingsDir(), platform = process.platform } = {}) {
  const file = path.join(dir, OFFLOAD_SETTINGS_FILE);
  const envFile = path.join(dir, '.env');
  let cached = null;
  let cachedMtime = -1;

  const stat = (f) => { try { return fs.statSync(f); } catch { return null; } };
  const openToOthers = (s) => platform !== 'win32' && Boolean(s.mode & 0o077);
  const write = (f, text) => {
    fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
    const tmp = `${f}.${process.pid}.tmp`;
    fs.writeFileSync(tmp, text, { mode: 0o600 });
    if (platform !== 'win32') fs.chmodSync(tmp, 0o600);
    fs.renameSync(tmp, f);
  };

  /** mtime of the settings file, 0 when there is none — part of a caller's cache key. */
  const mtime = () => stat(file)?.mtimeMs ?? 0;
  const exists = () => Boolean(stat(file));

  /** The settings in force: the file normalised; with no file, offload is off. */
  function getConfig() {
    const m = mtime();
    if (cached && m === cachedMtime) return cached;
    let raw = {};
    try { raw = JSON.parse(fs.readFileSync(file, 'utf8')); } catch { /* none or unreadable → defaults (off) */ }
    cached = normalizeOffloadConfig(raw);
    cachedMtime = m;
    return cached;
  }

  /** Replace the settings with `config` (normalised) — the first write, or a migration. */
  function replace(config) {
    const next = normalizeOffloadConfig(config);
    write(file, `${JSON.stringify(next, null, 2)}\n`);
    cached = next;
    cachedMtime = mtime();
    return next;
  }

  /** Merge a partial change and persist it. */
  const update = (patch) => replace(mergeOffloadPatch(getConfig(), patch));

  function readEnvFile() {
    const s = stat(envFile);
    if (!s) return { vars: {}, problem: '' };
    if (openToOthers(s)) return { vars: {}, problem: `${envFile} is readable by other users — make it owner-only (chmod 600)` };
    try { return { vars: parseEnv(fs.readFileSync(envFile, 'utf8')), problem: '' }; } catch { return { vars: {}, problem: `${envFile} cannot be read` }; }
  }

  /** { key, problem } for variable `name` in the shared .env. */
  function readKey(name) {
    const { vars, problem } = readEnvFile();
    return { key: String(vars[name] || '').trim(), problem };
  }

  /** Set `name` to `value` in the shared .env ('' removes it). Other lines are kept. */
  function writeKey(name, value) {
    let text = '';
    try { text = fs.readFileSync(envFile, 'utf8'); } catch { /* new file */ }
    write(envFile, setEnvLine(text, name, String(value || '').trim()));
  }

  return { dir, file, envFile, mtime, exists, getConfig, replace, update, readKey, writeKey };
}

// ── Seed ─────────────────────────────────────────────────────────────────────

/**
 * The shared settings as they stand in coding's routing config for the target
 * of `providerId`, for a machine with no shared file yet: the first save writes
 * this plus the edit, so creating the file changes nothing else. `config` is a
 * loaded routing config (routing-config.mjs loadRoutingConfig).
 */
export function seedFromRouting(config, providerId) {
  const sr = config?.semanticRouting;
  const t = sr?.targets?.find((x) => x.provider === providerId);
  const p = config?.providers?.[providerId];
  if (!t || !p) return normalizeOffloadConfig({});
  const fg = t.foreground || {};
  const limit = (m) => (m && Object.values(m).some((v) => v != null)
    ? Object.fromEntries(Object.entries(m).filter(([, v]) => v != null)) : undefined);
  return normalizeOffloadConfig({
    enabled: Boolean(sr.enabled && t.enabled !== false),
    // coding offloads every agent's work; glass reads these picks, coding does not.
    agents: { opencode: true, pi: true, copilot: true },
    target: {
      name: providerId,
      url: p.baseUrl || '',
      models: p.models || {},
      thinking: p.thinkingByBand || {},
      ...(p.vision ? { vision: { model: p.vision.model, maxInputTokens: p.vision.maxInputTokens ?? undefined, maxImages: p.vision.maxImages } } : {}),
    },
    bands: t.offloadBands || sr.offloadBands || [],
    maxInputTokens: limit(fg.maxInputTokens),
    timeoutMs: limit(fg.timeoutMs),
    maxInFlight: fg.maxInFlight ?? undefined,
  });
}

/**
 * The standard model as the settings dialog shows it: the one in force, the
 * routing file's default, this machine's override, and the ids it may be set to
 * (the catalogue of the provider the proxy-auto routes name).
 */
export function standardModelView(cfg, override = '') {
  const layers = cfg?.layers || {};
  const fileDefault = layers.machine?.proxy_auto?.standard_model || layers.team?.proxy_auto?.standard_model || '';
  const routes = Object.entries(cfg?.routes || {}).filter(([k, r]) => r.honorModelChoice && k.startsWith('fg-'));
  const providerId = routes[0]?.[1]?.provider || '';
  const p = cfg?.providers?.[providerId];
  const choices = p ? (p.availableModels?.length ? [...p.availableModels] : [...new Set(Object.values(p.models || {}))]) : [];
  return {
    model: cfg?.proxyAuto?.standardModel || '',
    fileDefault: String(fileDefault || ''),
    override: String(override || ''),
    provider: providerId,
    agents: routes.map(([k]) => k.split('/')[1]).filter(Boolean),
    choices,
  };
}

// ── HTTP ─────────────────────────────────────────────────────────────────────

export const OFFLOAD_SETTINGS_PATH = '/api/llm/offload';

function send(res, status, body) {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(body));
}

/**
 * Serve the shared settings over HTTP in the same contract as glass's daemon
 * (/api/offload), so one settings dialog drives both:
 *
 *   GET   /api/llm/offload        the view below
 *   PATCH /api/llm/offload        a partial change (mergeOffloadPatch)
 *   PUT   /api/llm/offload/key    { key } — '' removes it
 *   POST  /api/llm/offload/test   probe the endpoint now
 *
 * `deps`:
 *   store              createOffloadSettings()
 *   config()           the loaded routing config (seed + whether the file applied)
 *   provider           the target the file applies to (SHARED_OFFLOAD_PROVIDER)
 *   keyName            the variable its key is in (CLUSTER_OPS_KEY)
 *   key()              { key, problem } as the proxy reads it
 *   health()           { url, reachable, checkedAt, latencyMs, models, unloaded, error }
 *   reprobe()          probe the endpoint now (awaited)
 *   checkLocal(req)    { ok, reason } — writes are local-only
 *   onConfigWritten()  drop routing caches after a write
 *   log(msg)           never receives the key
 */
export async function handleOffloadSettingsApi(req, res, deps) {
  const urlPath = (req.url || '').split('?')[0];
  if (urlPath !== OFFLOAD_SETTINGS_PATH && !urlPath.startsWith(`${OFFLOAD_SETTINGS_PATH}/`)) return false;
  const { store } = deps;

  const view = () => {
    let cfg = null;
    try { cfg = deps.config(); } catch { /* the view still answers; `routing` says nothing */ }
    const config = store.exists() ? store.getConfig() : seedFromRouting(cfg, deps.provider);
    const { key, problem } = deps.key();
    const h = deps.health() || {};
    return {
      config,
      keySet: Boolean(key),
      keyFile: deps.keyName,
      keyProblem: key ? '' : (problem || ''),
      health: {
        url: h.url || '', reachable: h.reachable === true, checkedAt: h.checkedAt || 0, latencyMs: h.latencyMs || 0,
        models: Array.isArray(h.models) ? h.models : [], unloaded: Array.isArray(h.unloaded) ? h.unloaded : [],
        error: h.error || '', current: (h.url || '') === config.target.url,
      },
      // Where the settings live and what coding made of them.
      settings: {
        file: store.file,
        envFile: store.envFile,
        exists: store.exists(),
        provider: deps.provider,
        applied: Boolean(cfg?.sharedOffload?.applied),
        error: cfg?.sharedOffload?.error || null,
      },
      standard: standardModelView(cfg, config.standardModel),
    };
  };

  if (req.method === 'GET' && urlPath === OFFLOAD_SETTINGS_PATH) {
    send(res, 200, view());
    return true;
  }
  const route = `${req.method} ${urlPath}`;
  const known = [`PATCH ${OFFLOAD_SETTINGS_PATH}`, `PUT ${OFFLOAD_SETTINGS_PATH}/key`, `POST ${OFFLOAD_SETTINGS_PATH}/test`];
  if (!known.includes(route)) {
    send(res, 404, { error: `no route for ${route}`, type: 'NOT_FOUND' });
    return true;
  }
  const guard = deps.checkLocal(req);
  if (!guard.ok) {
    send(res, 403, { error: `offload settings change only from this machine: ${guard.reason}`, type: 'FORBIDDEN' });
    return true;
  }
  let raw = '';
  for await (const chunk of req) raw += chunk;
  let body;
  try {
    body = JSON.parse(raw || '{}');
    if (!isMap(body)) throw new Error('body must be a JSON object');
  } catch (err) {
    send(res, 400, { error: `invalid JSON body: ${err.message}`, type: 'BAD_REQUEST' });
    return true;
  }

  try {
    if (route === known[0]) {
      if (typeof body.standardModel === 'string' && body.standardModel.trim()) {
        let cfgNow = null;
        try { cfgNow = deps.config(); } catch { /* checked against nothing: the load reports it */ }
        const { choices } = standardModelView(cfgNow);
        if (choices.length && !choices.includes(body.standardModel.trim())) {
          send(res, 400, { error: `standard model "${body.standardModel.trim()}" is not one of ${choices.join(', ')}`, type: 'BAD_REQUEST' });
          return true;
        }
      }
      const before = store.exists() ? store.getConfig() : seedFromRouting(deps.config(), deps.provider);
      const next = store.replace(mergeOffloadPatch(before, body));
      deps.onConfigWritten?.();
      deps.log?.(`offload settings written to ${store.file}: ${next.enabled ? 'on' : 'off'}, bands ${next.bands.join(', ') || 'none'}`);
      if (before.target.url !== next.target.url) await deps.reprobe?.();
    } else if (route === known[1]) {
      if (typeof body.key !== 'string') throw new Error('key must be a string');
      if (/[\r\n]/.test(body.key)) throw new Error('key must be one line');
      store.writeKey(deps.keyName, body.key);
      deps.onKeyWritten?.(body.key.trim());
      deps.log?.(`${deps.keyName} ${body.key.trim() ? 'updated' : 'removed'} in ${store.envFile}`);
      await deps.reprobe?.();
    } else {
      await deps.reprobe?.();
    }
  } catch (err) {
    send(res, 400, { error: err.message, type: 'OFFLOAD_SETTINGS_INVALID' });
    return true;
  }
  send(res, 200, view());
  return true;
}
