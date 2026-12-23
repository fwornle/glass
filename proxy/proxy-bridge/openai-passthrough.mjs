// proxy-bridge/openai-passthrough.mjs
//
// A MEASURING PASSTHROUGH for the OpenAI wire (chat/completions and the Responses
// API): forward the agent's request verbatim to the host it was going to anyway,
// with the agent's own credentials, stream the response straight back, and tap
// the usage into token_usage + the per-run context capture — with the call's
// time to first token (streams only), reasoning tokens and tool-call count.
//
// Unlike server.mjs's OpenAI shim, nothing here chooses a provider or a model,
// re-frames a stream or answers the call itself — the agent's provider, model and
// login stay exactly what the agent configured. Used by glass's daemon for
// traffic it intercepts (copilot, opencode's providers, pi's providers).
//
// One opt-in exception (offload.mjs): with `offload` given and switched on for
// this agent, an easy chat call may be answered by the user's own endpoint
// instead; whatever fails there before the first byte falls back to the forward
// below, unchanged.
//
// The changes to the request: a streamed chat/completions call that did not
// ask for usage gets stream_options.include_usage = true, because without it the
// stream carries no usage at all. The client then sees one extra final chunk with
// `choices: []`, which the OpenAI wire defines for exactly this option. And a chat
// call over its provider's size limit (REQUEST_BYTE_LIMITS) has its oldest images
// replaced by a note (fitImagesToSize); one the provider still answers 413 is
// sent once more without any image the model has already seen.

import { randomUUID } from 'node:crypto';
import { buildAnthropicForwardHeaders } from './anthropic-headers.mjs';
import {
  forwardWithRetry, upstreamUrl, copyResponseHeaders, pipeAndTap, answeringProvider, readRequestBody, parseRequestJson,
} from './anthropic-forward.mjs';
import { createOpenAIUsageTap, tapCapturesRawBodies, ttftOf } from './measurement.mjs';
import { responsesAsChat } from './responses-chat.mjs';
import {
  normalizeOffloadConfig, offloadRowFields, fitImagesToSize, COPILOT_MAX_REQUEST_BYTES,
  OFFLOAD_DECIDED_HEADER, offloadDecidedValue,
} from './offload.mjs';
import { stampTrail } from './routing-trail.mjs';
import { errorDetail } from './log-format.mjs';

const NO_USAGE = Object.freeze({
  input: 0, output: 0, cacheRead: 0, cacheWrite: 0, reasoning: 0, sawUsage: false, model: '', rawResponse: '', toolCalls: 0, cacheReported: false,
});

/**
 * The most bytes a provider's API takes in one request, where we know it. The
 * agent's body is forwarded as it is, so only a few bytes of framing are left over.
 */
const REQUEST_BYTE_LIMITS = { 'github-copilot': COPILOT_MAX_REQUEST_BYTES };
const REQUEST_SIZE_MARGIN = 16 * 1024;

/** 'chat' | 'responses' | null (a path this tap does not measure). */
export function openAIWireOf(url) {
  const p = (url || '').split('?')[0];
  if (/\/chat\/completions$/.test(p)) return 'chat';
  if (/\/responses$/.test(p)) return 'responses';
  return null;
}

/**
 * The body actually forwarded: the original bytes, unless a streamed chat call
 * has to be asked for its usage.
 */
export function withUsageRequested(wire, rawBody, reqJson) {
  if (wire !== 'chat' || !reqJson || reqJson.stream !== true) return rawBody;
  if (reqJson.stream_options && reqJson.stream_options.include_usage === true) return rawBody;
  return JSON.stringify({ ...reqJson, stream_options: { ...(reqJson.stream_options || {}), include_usage: true } });
}

/** Whether `base` (scheme://host[:port]) is this machine: another router, not a provider. */
export function isLoopbackBase(base) {
  try {
    const h = new URL(String(base)).hostname.replace(/^\[|\]$/g, '').toLowerCase();
    return h === 'localhost' || h === '::1' || /^127\./.test(h);
  } catch { return false; }
}

/**
 * Forward any request to upstreamBase unchanged, with no tap (the catalogue,
 * token exchange and telemetry calls an intercepted agent also makes).
 */
export async function forwardPlain(req, res, { fetch, upstreamBase, logErr = () => {} }) {
  const body = ['GET', 'HEAD'].includes(req.method) ? undefined : await readRequestBody(req);
  const { upstream, lastErr } = await forwardWithRetry(upstreamUrl(upstreamBase, req.url), {
    method: req.method, headers: buildAnthropicForwardHeaders(req.headers, null), body,
  }, { fetch, attempts: 1, backoffMs: [0], logErr, label: 'forward' });
  if (!upstream) {
    res.writeHead(502, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: `forward failed: ${lastErr?.message || lastErr}` }));
    return;
  }
  res.writeHead(upstream.status, copyResponseHeaders(upstream));
  const isSse = (upstream.headers.get('content-type') || '').includes('text/event-stream');
  await pipeAndTap(upstream, res, { isSse, onChunk: () => {}, onBody: () => {}, logErr, label: 'forward' });
}

/**
 * Serve one OpenAI-wire call: forward, stream back, tap.
 *
 * @param {object} o
 * @param {object} o.measurement   createMeasurement(...) of the caller
 * @param {Function} o.fetch       fetch for the upstream call
 * @param {string} o.upstreamBase  scheme://host the agent was talking to
 * @param {string} o.provider      the account label for the row (e.g. github-copilot)
 * @param {string} o.agent         the agent the call belongs to
 * @param {string} [o.taskId]      the run it is bound to ('' → unbound, no capture)
 * @param {string} [o.project]
 * @param {{offloader: object, getConfig: Function}|null} [o.offload]  opt-in offload (offload.mjs)
 * @param {Function|null} [o.onTurn]  the job-class tagger's observe (job-class.mjs); it returns
 *   at once and labels in the background. glass passes it only when labelling is on.
 */
export async function handleOpenAIPassthrough(req, res, {
  measurement, fetch, upstreamBase, provider, agent, taskId = '', project = '',
  attempts = Number(process.env.LLM_PROXY_FORWARD_ATTEMPTS || 3), backoffMs = [0, 300, 900],
  logErr = () => {}, offload = null, onTurn = null,
}) {
  const wire = openAIWireOf(req.url);
  if (req.method !== 'POST' || !wire) return forwardPlain(req, res, { fetch, upstreamBase, logErr });

  const raw = await readRequestBody(req);
  const reqJson = parseRequestJson(raw, req.headers['content-encoding']);
  const body = withUsageRequested(wire, raw, reqJson);
  const fwdHeaders = buildAnthropicForwardHeaders(req.headers, null);
  // A rewritten body is plain JSON, whatever encoding the original came in.
  if (body !== raw) for (const k of Object.keys(fwdHeaders)) if (k.toLowerCase() === 'content-encoding') delete fwdHeaders[k];
  // The context capture reads the chat shape; a Responses request is converted.
  const chatBody = reqJson ? (wire === 'responses' ? responsesAsChat(reqJson) : reqJson) : null;
  const captureRaw = tapCapturesRawBodies(taskId);
  const proc = `token-adapter-${agent}`;
  // From the request as sent: a Responses request's hosted tools (web_search, …)
  // are dropped by the chat conversion but still make it a loop call.
  const callKind = reqJson ? (Array.isArray(reqJson.tools) && reqJson.tools.length ? 'main' : 'side') : '';

  if (chatBody && taskId) measurement.captureOpenAIBreakdown({ oaBody: chatBody, agent, taskId });
  // A call with tools is a turn of the agent's loop; one without is a utility
  // call (a title, a summary), which carries no job of its own.
  if (onTurn && chatBody) {
    try {
      onTurn({ messages: chatBody.messages, agent, project, kind: callKind === 'main' ? 'main' : 'utility', headers: req.headers, taskId });
    } catch { /* a label is never worth a request */ }
  }

  const startTime = Date.now();

  // Opt-in offload. Only an agent the user switched on gets route columns at all;
  // everyone else's rows stay exactly the passthrough's.
  let routing = null;
  const cfg = offload ? normalizeOffloadConfig(offload.getConfig()) : null;
  if (cfg && cfg.enabled && cfg.agents[agent]) {
    const decision = await offload.offloader.decide({ agent, wire, body: reqJson, taskId });
    let outcome = null;
    if (decision.offload) {
      // The target answers in chat/completions whichever wire the agent speaks.
      const tap = createOpenAIUsageTap({ wire: 'chat', captureRaw });
      outcome = await offload.offloader.serve({
        res, wire, body: reqJson, decision, onChunk: (v) => tap.sseChunk(v), onBody: (b) => tap.jsonBody(b),
      });
      if (outcome.served) {
        if (chatBody) {
          measurement.recordOpenAITap({
            provider, wire, body: chatBody, proc, agent, project, requestId: `offload-${randomUUID()}`, taskId,
            usage: tap.usage, latencyMs: Date.now() - startTime, ttftMs: ttftOf(tap.usage, startTime), captureRaw, upstream: cfg.target.url, callKind,
            routing: offloadRowFields({ agent, cfg, decision, outcome, fromProvider: provider }),
          });
        }
        return;
      }
      logErr(`offload to ${cfg.target.name} failed after ${outcome.ms} ms, forwarding: ${outcome.error}`);
    }
    routing = offloadRowFields({ agent, cfg, decision, outcome, fromProvider: provider });
    // Forwarding to another router on this machine (coding's proxy is pi's
    // provider where both are installed): say the offload was decided, so it does
    // not ask the same target again. Never on the wire to a provider.
    const decided = isLoopbackBase(upstreamBase)
      ? offloadDecidedValue(outcome && !outcome.served ? { ...decision, offload: false, fallbackReason: outcome.fallbackReason || decision.fallbackReason || 'error' } : decision)
      : '';
    if (decided) fwdHeaders[OFFLOAD_DECIDED_HEADER] = decided;
  }

  // A routed call that nothing answered still gets its row (zero tokens), so the routing
  // history counts it; only calls the offload router looked at are written this way.
  const recordUnserved = (finalStatus) => {
    if (!routing || !chatBody) return;
    measurement.recordOpenAITap({
      provider, wire, body: chatBody, proc, agent, project, requestId: `oa-unserved-${randomUUID()}`, taskId,
      usage: NO_USAGE, latencyMs: Date.now() - startTime, captureRaw: false, upstream: upstreamBase, callKind, unserved: true,
      routing: { ...routing, attempt_trail: stampTrail(routing.attempt_trail, { target: 'none', finalStatus }) },
    });
  };

  // An agent that keeps reading screenshots back passes the provider's size limit
  // after a dozen or so, and every turn after fails: drop the oldest images first.
  let sentBody = body;
  let sentJson = reqJson;
  const resend = (json) => {
    sentJson = json;
    sentBody = withUsageRequested(wire, JSON.stringify(json), json);
    for (const k of Object.keys(fwdHeaders)) if (k.toLowerCase() === 'content-encoding') delete fwdHeaders[k];
  };
  const limit = REQUEST_BYTE_LIMITS[provider];
  if (limit && wire === 'chat' && reqJson) {
    const fit = fitImagesToSize(reqJson, limit - REQUEST_SIZE_MARGIN);
    if (fit.omitted) {
      logErr(`openai ${wire} to ${provider}: request over ${limit} bytes — dropped ${fit.omitted} earlier image(s), now ${fit.bytes} bytes`);
      resend(fit.body);
    }
  }
  const forward = () => forwardWithRetry(upstreamUrl(upstreamBase, req.url), {
    method: 'POST', headers: fwdHeaders, body: sentBody,
  }, { fetch, attempts, backoffMs, logErr, label: `openai ${wire}` });

  let { upstream, lastErr } = await forward();
  if (upstream?.status === 413 && wire === 'chat' && sentJson) {
    const all = fitImagesToSize(sentJson, 0);
    if (all.omitted) {
      logErr(`openai ${wire} to ${provider}: request too large (413) — retrying once without ${all.omitted} earlier image(s)`);
      await upstream.body?.cancel().catch(() => {});
      resend(all.body);
      ({ upstream, lastErr } = await forward());
    }
  }
  if (!upstream) {
    logErr(`openai ${wire} forward failed after ${attempts} attempts (non-fatal): ${errorDetail(lastErr)}`);
    recordUnserved('cloud_unreachable');
    res.writeHead(502, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ error: { type: 'api_error', message: `proxy forward failed after ${attempts} attempts: ${lastErr?.message || lastErr}` } }));
    return;
  }

  const requestId = upstream.headers.get('x-request-id') || upstream.headers.get('request-id') || `oa-${randomUUID()}`;
  const isSse = (upstream.headers.get('content-type') || '').includes('text/event-stream');
  res.writeHead(upstream.status, copyResponseHeaders(upstream));

  const usageTap = createOpenAIUsageTap({ wire, captureRaw });
  await pipeAndTap(upstream, res, {
    isSse, onChunk: (v) => usageTap.sseChunk(v), onBody: (b) => usageTap.jsonBody(b), logErr, label: `openai ${wire}`,
  });

  if (!upstream.ok) recordUnserved(`cloud_http_${upstream.status}`);
  else if (chatBody) {
    measurement.recordOpenAITap({
      // A routing upstream (this proxy, as an opencode provider) names the account
      // that answered; the label the agent gave the router is not a provider.
      provider: answeringProvider(upstream, provider), wire, body: chatBody, proc, agent, project, requestId, taskId,
      usage: usageTap.usage, latencyMs: Date.now() - startTime, ttftMs: ttftOf(usageTap.usage, startTime), captureRaw,
      upstream: upstreamBase, callKind, routing,
    });
  }
}
