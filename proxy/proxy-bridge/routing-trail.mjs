// proxy-bridge/routing-trail.mjs
//
// Serialise what happened to a call on its way to a provider, for the
// `attempt_trail` column on token_usage.
//
// ── Why this exists ──────────────────────────────────────────────────────────
// token_usage used to record only where a call LANDED (provider, model,
// process). That is enough to draw a pie chart and nothing else: it cannot tell
// a fallback from a route change, cannot say which candidate failed first, and
// cannot distinguish "the config never offered this provider" from "the config
// offered it and it was unreachable". The Flow tab papered over the gap by
// inferring — "a thick edge means work is landing somewhere the config never
// sent it" — which is a guess dressed as a finding.
//
// Everything needed was already in scope at dispatch and simply thrown away.
// This module is the write-down.
//
// ── The empty-string contract ────────────────────────────────────────────────
// The overwhelming majority of calls succeed on the first candidate with nothing
// skipped. Those MUST serialise to '' and not '{}': the column is on every row
// of a table that grows by thousands a day, and two bytes of JSON punctuation
// per row buys nothing. '' also makes "was anything unusual about this call?" a
// falsy check rather than a parse.
//
// ── Telemetry fields ─────────────────────────────────────────────────────────
// A routed call carries `target` (who served it: `local` = a self-hosted
// endpoint, `cloud` = a hosted provider, `none` = nothing answered) and, when
// the provider meant to serve it did not, `fallbackReason` (a failure class,
// FALLBACK_REASONS). A call glass's offload router kept on the provider by
// policy carries `skipCode` instead (SKIP_CODES — not a failure). A call nothing
// answered carries `finalStatus`. Such a row always has a trail, so the empty
// contract above holds for every other row, not for these.
//
// PURE — no I/O, no clock, no process.env. The caller supplies everything.

/** Who served the call: the local endpoint, the agent's own provider, or nobody. */
export const TARGETS = Object.freeze(['local', 'cloud', 'none']);

/**
 * The failure classes — the ONE vocabulary for why a provider did not serve a call,
 * whichever path tried it: the fallback chain (server.mjs, classifyFailure() in
 * routing-config.mjs, whose `retry_on` is validated against this list) and glass's
 * offload router (offload.mjs). Stored per failed attempt (`attempts[].error`) and,
 * for the first one, as the row's `fallbackReason`. `overloaded` is a provider that
 * answered "busy" (429 from a self-hosted endpoint, 503 with Retry-After or overload
 * wording, the offload router's in-flight limit) — distinct from one that is down.
 * `model_not_found` is a provider that answered but does not serve the model id the
 * band table named (a 404 naming the model): the account is fine, the config is stale.
 */
export const FAILURE_CLASSES = Object.freeze([
  'quota_exhausted', 'content_filtered', 'provider_unavailable', 'model_not_found', 'network_error', 'timeout', 'gateway_5xx', 'overloaded',
]);

/** A failure no class covers: a genuine client or model error (stored as 'error'). */
export const FAILURE_OTHER = 'error';

/** Why the intended provider did not serve a call: a failure class, or FAILURE_OTHER. */
export const FALLBACK_REASONS = Object.freeze([...FAILURE_CLASSES, FAILURE_OTHER]);

/**
 * Map a provider error message onto one of FAILURE_CLASSES, or null
 * when it is a genuine client/model error that must NOT trigger a fallback.
 * This is the ONE place a message becomes a routing decision.
 *
 * Lives next to FAILURE_CLASSES because the vocabulary it emits is the one
 * routing-config.mjs validates `retry_on` against — keeping them apart is how
 * `timeout` was able to hide inside `network_error` untested. routing-config.mjs
 * re-exports it.
 *
 * Order matters twice over:
 *   - quota is checked before the generic 4xx/5xx tests, because a quota refusal
 *     often arrives AS a 402/429 and must not be misread as a plain gateway blip
 *     (one means "this account is spent", the other "try again");
 *   - `timeout` is checked before `gateway_5xx`, so "gateway timeout" keeps the
 *     deadline semantics it has always had rather than acquiring 5xx ones.
 *
 * `aborted` is grouped with the timeouts on the same reasoning: the client gave
 * up waiting. Whether the deadline was ours or theirs, waiting again on the same
 * provider cannot help.
 *
 * `content_filtered` comes first: the provider's own filter refused the prompt
 * (CONTENT_FILTERED, see assertNotFiltered in shim-tools.mjs). It is a class so
 * an operator CAN list it in `retry_on`, but it is not listed by default —
 * re-sending a prompt one provider's safety filter refused to another provider
 * is a policy decision, not a transport retry.
 *
 * `overloaded` needs the HTTP answer itself (`ctx`), so only a caller that has it can
 * produce it — glass's offload router does; the chain passes a message only and keeps
 * exactly the classes it always had. It is the provider saying "busy, not down": a 429
 * from a self-hosted endpoint (no quota to exhaust there), or a 503 with Retry-After or
 * overload wording. The 503 split is a heuristic — only the wording tells busy from down.
 *
 * @param {string} msg provider error message
 * @param {{status?: number, retryAfter?: string, body?: string, selfHosted?: boolean}} [ctx]
 * `model_not_found` is checked before the generic tests: a 404 naming the model means
 * this provider does not serve the id its band table picked (a cluster that changed its
 * served aliases, a retired model). The next provider in the chain picks its own model
 * from its own band table, so it is unaffected and the call should move on to it.
 *
 * @returns {'quota_exhausted'|'content_filtered'|'provider_unavailable'|'model_not_found'|'network_error'|'timeout'|'gateway_5xx'|'overloaded'|null}
 */
export function classifyFailure(msg, ctx = {}) {
  const m = String(msg || '');
  if (ctx.status === 429 && ctx.selfHosted) return 'overloaded';
  if (ctx.status === 503 && (ctx.retryAfter || /overload|busy|capacity|queue|too many|rate.?limit/i.test(`${ctx.body || ''} ${m}`))) return 'overloaded';
  if (/CONTENT_FILTERED/.test(m)) return 'content_filtered';
  if (/model[_ ]not[_ ]found|\bmodel\b[^\n]{0,120}\bdoes not exist|\b404\b[^\n]{0,40}\bmodel\b/i.test(m)) return 'model_not_found';
  if (/QUOTA_EXHAUSTED|quota[_ ]exceeded|rate limit|\b429\b|\b402\b/i.test(m)) return 'quota_exhausted';
  if (/AUTH_ERROR|unauthorized|\b401\b|\b403\b|PROVIDER_UNAVAILABLE|not configured|no dispatch arm/i.test(m)) return 'provider_unavailable';
  if (/ECONNRESET|ECONNREFUSED|ENOTFOUND|EPIPE|socket hang up|fetch failed|network/i.test(m)) return 'network_error';
  if (/timeout|timed out|aborted/i.test(m)) return 'timeout';
  if (/\b50[0234]\b|bad gateway|service unavailable|gateway timeout/i.test(m)) return 'gateway_5xx';
  return null;
}

/** Why a call stayed on the provider without local being a candidate (not a fallback). */
export const SKIP_CODES = Object.freeze([
  'offload_off', 'agent_not_offloadable', 'agent_off', 'no_endpoint', 'wire_unsupported', 'request_unreadable',
  'session_promoted', 'turn_unknown', 'turn_kept', 'band_not_offloaded', 'no_model', 'has_images', 'too_many_images',
  'too_large', 'too_slow',
]);

/**
 * Build the trail object. Returns null when there is nothing to report, which
 * is what makes the empty case cheap.
 *
 * @param {object} input
 * @param {Array<{provider: string, model?: string, error?: string, ms?: number}>} [input.attempts]
 *   Candidates that were TRIED and failed, in order. The one that succeeded is
 *   not here — it is the row's own provider/model columns.
 * @param {Array<{provider: string, reason: string}>} [input.configSkipped]
 *   Candidates the CONFIG removed before dispatch: capability gate, network
 *   guard, disabled provider.
 * @param {Array<{provider: string, model?: string}>} [input.runtimeDropped]
 *   Candidates the config offered but that were not reachable this minute.
 *   Kept apart from configSkipped because the fixes are different — one is an
 *   edit to a YAML file, the other is a login or a VPN.
 * @param {string} [input.offloadSkipped]
 *   Why semantic routing did NOT move this call, when it was a candidate.
 *   Recording the non-event matters: without it, a call that stayed on copilot
 *   because the guard failed is indistinguishable from one that was never
 *   eligible.
 * @returns {object|null}
 */
export function buildRoutingTrail({
  attempts = [],
  configSkipped = [],
  runtimeDropped = [],
  offloadSkipped = '',
  classifier = '',
  target = '',
  fallbackReason = '',
  skipCode = '',
  finalStatus = '',
  imagesOmitted = 0,
} = {}) {
  const trail = {};

  const cleanAttempts = (attempts || [])
    .filter(a => a && a.provider)
    .map(a => ({
      provider: String(a.provider),
      ...(a.model ? { model: String(a.model) } : {}),
      // The error CLASS, not the message. A message can carry a prompt fragment
      // or an upstream request id; a class is what you group by anyway.
      ...(a.error ? { error: String(a.error) } : {}),
      ...(Number.isFinite(a.ms) ? { ms: Math.round(a.ms) } : {}),
    }));
  if (cleanAttempts.length) trail.attempts = cleanAttempts;

  const skipped = [
    ...(configSkipped || [])
      .filter(s => s && s.provider)
      .map(s => ({ provider: String(s.provider), reason: String(s.reason || ''), kind: 'config' })),
    ...(runtimeDropped || [])
      .filter(s => s && s.provider)
      .map(s => ({ provider: String(s.provider), reason: 'not reachable', kind: 'runtime' })),
  ];
  if (skipped.length) trail.skipped = skipped;

  if (offloadSkipped) trail.offloadSkipped = String(offloadSkipped);

  // Images from earlier turns the offloaded call went without (offload.mjs
  // stripOldImages): the local model answered a history with notes in their place.
  if (Number.isFinite(imagesOmitted) && imagesOmitted > 0) trail.imagesOmitted = Math.round(imagesOmitted);

  // What the prompt classifier did, or why it did nothing. Recorded for the same
  // reason offloadSkipped is: the non-event is the interesting half. "band was
  // medium" does not distinguish "the agent asked for medium" from "the
  // classifier was never eligible to look" from "it looked and said medium",
  // and those have completely different fixes. route_band alone cannot say.
  //
  // Lives in this JSON blob rather than a new token_usage column deliberately:
  // it is per-row diagnostic text, not something anyone aggregates, and a column
  // would mean a src/token-usage.ts change plus a migration plus `npm run build`
  // for a field the dashboard would never GROUP BY.
  if (classifier) trail.classifier = String(classifier);

  if (TARGETS.includes(target)) trail.target = target;
  if (FALLBACK_REASONS.includes(fallbackReason)) trail.fallbackReason = fallbackReason;
  if (SKIP_CODES.includes(skipCode)) trail.skipCode = skipCode;
  if (finalStatus) trail.finalStatus = String(finalStatus).slice(0, 60);

  return Object.keys(trail).length ? trail : null;
}

/**
 * A stored trail with more fields merged in — for facts learned after the row's
 * routing columns were built (what the response reported, that nothing answered).
 * An unreadable trail is replaced.
 *
 * @param {string} raw
 * @param {object} patch fields of buildRoutingTrail
 * @returns {string}
 */
export function stampTrail(raw, patch) {
  const base = parseRoutingTrail(raw) || {};
  const merged = buildRoutingTrail({ ...base, ...patch });
  return merged ? JSON.stringify({ ...base, ...merged }) : '';
}

/**
 * The column value. '' when there is nothing to say — see the contract above.
 *
 * Never throws. This runs inside logCall, which is explicitly best-effort ("a DB
 * hiccup must never fail the LLM call"); a serialisation bug here must not be
 * the thing that turns a served completion into a 500. An unserialisable trail
 * degrades to '' — the same as no trail, which is the truthful fallback since
 * we then genuinely have nothing to report.
 *
 * @param {object} input see buildRoutingTrail
 * @returns {string}
 */
export function serializeRoutingTrail(input) {
  try {
    const trail = buildRoutingTrail(input);
    return trail ? JSON.stringify(trail) : '';
  } catch {
    return '';
  }
}

/**
 * Read a stored trail back. '' / null / malformed all yield null rather than
 * throwing, because this is called from an aggregation loop over rows written by
 * older builds and one bad row must not take out the whole query.
 *
 * @param {string} raw
 * @returns {object|null}
 */
export function parseRoutingTrail(raw) {
  if (!raw || typeof raw !== 'string') return null;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch {
    return null;
  }
}

/**
 * Normalise a failure class for storage.
 *
 * Deliberately NOT a second classifier: server.mjs already has classifyFailure(),
 * and that one is authoritative because llm-fallback.yaml's `retry_on` is matched
 * against its output — the chain literally advances on what it returns. A private
 * copy here would drift, and then the dashboard would group failures differently
 * from the engine that acted on them, which is worse than not grouping at all.
 *
 * The caller passes classifyFailure(msg) through. Its `null` means "not a
 * fallback class" — a genuine client or model error, which is real information
 * (it is why the chain did NOT advance) and is stored as 'error'.
 *
 * The raw message is never stored: it is the one part of a failure that can echo
 * request content back into the DB.
 *
 * @param {string|null} failureClass output of server.mjs classifyFailure()
 * @returns {string}
 */
export function normalizeFailureClass(failureClass) {
  return failureClass || FAILURE_OTHER;
}
