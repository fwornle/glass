// proxy-bridge/routing-decision.mjs
//
// ONE verdict per call — "was it demoted, and if not, why not?" — read from a
// token_usage row. Both dashboards (coding's and glass's) show this and nothing
// else needs to parse `attempt_trail` for it: the trail stays the record, this is
// the reading of it.
//
// Two producers write the trail and this reads both:
//   • the proxy's semantic routing (server.mjs / routing-config.mjs): the reason a
//     call stayed is the free sentence `offloadSkipped`; a demoted call carries
//     `offloaded_from`; a fallback from the cluster leaves the cluster in
//     `attempts` (failed) or `skipped` (kind runtime, not reachable).
//   • glass's offload router (offload.mjs): `target` local|cloud|none, a policy
//     `skipCode` (routing-trail SKIP_CODES) or a failure `fallbackReason`.
//
// PURE — no I/O. Unknown shapes fall to verdict 'standard' with reason 'other'
// and the raw sentence, never to an exception: a dashboard that throws on one
// odd row shows nothing at all.

/** The verdicts, in the order a summary lists them. */
export const VERDICTS = Object.freeze(['demoted', 'experiment', 'standard', 'picked', 'fallback', 'failed']);

/** What each verdict means, for a legend. */
export const VERDICT_TEXT = Object.freeze({
  demoted: 'sent to the local cluster',
  experiment: 'a trial of an A/B experiment — sent to the model under test, never demoted',
  standard: 'answered by the standard model',
  picked: 'model picked in the agent — never demoted',
  fallback: 'meant for the cluster, which could not serve it',
  failed: 'nothing answered',
});

/**
 * Reason codes: one per call, why it was NOT demoted (or, for a fallback, why the
 * cluster did not serve it). Each has a short label for a column and a filter.
 */
export const REASONS = Object.freeze({
  ab_trial: 'A/B trial',
  picked: 'model picked in the agent',
  images: 'has images (no image model on the cluster)',
  too_many_images: 'more images than the cluster\u2019s image model takes',
  too_large: 'prompt too large for the cluster',
  too_slow: 'prompt too slow to prefill in time',
  busy: 'cluster busy',
  band: 'band not demoted by the policy',
  scope: 'cluster does not take this kind of work',
  route_opt_out: 'route never demotes (offload: false)',
  no_target: 'no cluster on this network',
  offload_off: 'offload switched off',
  agent_off: 'offload off for this agent',
  turn: 'tool-loop call — follows its turn\u2019s first call',
  unreachable: 'cluster not reachable',
  cluster_error: 'cluster answered with an error',
  pinned: 'a model pinned for measurement',
  transport: 'Claude Code wire — cannot be demoted',
  wire: 'uses an API feature the cluster does not have',
  other: 'other',
});

const parseTrail = (raw) => {
  if (!raw) return {};
  if (typeof raw === 'object') return raw;
  try { const t = JSON.parse(raw); return t && typeof t === 'object' ? t : {}; } catch { return {}; }
};

const LOCAL_PROVIDER = /^qwen-|^local$|^offload/;

/** The reason a failure class of the cluster stands for (routing-trail FAILURE_CLASSES). */
const FAILURE_REASON = Object.freeze({
  overloaded: 'busy', network_error: 'unreachable', provider_unavailable: 'unreachable', timeout: 'unreachable', error: 'cluster_error', gateway_5xx: 'cluster_error',
});

/** The reason code (and a detail) for a proxy `offloadSkipped` sentence. */
export function reasonOfSentence(s) {
  const t = String(s || '');
  let m;
  if (/^caller chose model "/.test(t)) return { code: 'picked', detail: (/"([^"]+)"/.exec(t) || [])[1] || '' };
  if ((m = /request carries (\d+) images?; .* takes up to (\d+)/.exec(t))) return { code: 'too_many_images', detail: `${m[1]} > ${m[2]} images` };
  if ((m = /request carries (\d+) image/.exec(t))) return { code: 'images', detail: `${m[1]} image(s)` };
  if ((m = /prompts up to (\d+) tokens and this one is ~(\d+)/.exec(t))) return { code: 'too_large', detail: `~${m[2]} > ${m[1]} tokens` };
  if ((m = /need ~(\d+) s of prefill on \S+; limit (\d+) s \((\d+)% of the (\d+) s (\w+) budget\)/.exec(t))) return { code: 'too_slow', detail: `~${m[1]} s > ${m[2]} s limit (${m[3]}% of ${m[4]} s ${m[5]})` };
  if ((m = /need ~(\d+) s of prefill on \S+; answer within (\d+) s \((\w+)\)/.exec(t))) return { code: 'too_slow', detail: `~${m[1]} s > ${Math.round(m[2] * 0.8)} s limit (80% of ${m[2]} s ${m[3]})` };
  if ((m = /^no server behind "[^"]+" serves (\S+) right now/.exec(t))) return { code: 'unreachable', detail: `no server has ${m[1]}` };
  if ((m = /already has (\d+) call\(s\) in flight \(foreground limit (\d+)\)/.exec(t))) return { code: 'busy', detail: `${m[1]} in flight, limit ${m[2]}` };
  if ((m = /^band "(\w+)" is not in offload_bands/.exec(t))) return { code: 'band', detail: `${m[1]} not in the policy` };
  if ((m = /takes bands \[([^\]]*)\] and this is (\w+) work/.exec(t))) return { code: 'band', detail: `${m[2]} — cluster takes [${m[1]}]` };
  if ((m = /serves (?:(\w+) work for )?scope \[([^\]]*)\] and this is (\w+) work/.exec(t))) return { code: 'scope', detail: `${m[3]} — ${m[1] ? `${m[1]} only for ` : ''}[${m[2]}]` };
  if ((m = /^route (\S+) sets offload: false/.exec(t))) return { code: 'route_opt_out', detail: m[1] };
  if ((m = /^no offload target for network=(\w+)/.exec(t))) return { code: 'no_target', detail: `network ${m[1]}` };
  if (/replay arm|job class is proven|model profile/.test(t)) return { code: 'pinned', detail: (/"([^"]+)"/.exec(t) || [])[1] || '' };
  if (/foreground transport/.test(t)) return { code: 'transport', detail: '' };
  if ((m = /^Responses API call with (.+), which chat\/completions has no form for/.exec(t))) return { code: 'wire', detail: m[1] };
  // Kept by the router in front (glass): its own skip code or failure class says why.
  if ((m = /^the offload was decided before this proxy \((\w+); (\w+)\)/.exec(t))) {
    const r = m[2] in FAILURE_REASON ? { code: FAILURE_REASON[m[2]], detail: '' } : reasonOfSkipCode(m[2]);
    return { ...r, detail: [r.detail, `decided by ${m[1]}`].filter(Boolean).join(', ') };
  }
  return { code: 'other', detail: t };
}

/** The reason code (and a detail) for one of glass's SKIP_CODES. */
function reasonOfSkipCode(code) {
  switch (code) {
    case 'has_images': return { code: 'images', detail: '' };
    case 'too_many_images': return { code: 'too_many_images', detail: '' };
    case 'too_large': return { code: 'too_large', detail: '' };
    case 'too_slow': return { code: 'too_slow', detail: '' };
    case 'band_not_offloaded': case 'no_model': return { code: 'band', detail: '' };
    case 'turn_kept': case 'turn_unknown': case 'session_promoted': return { code: 'turn', detail: code.replace('_', ' ') };
    case 'wire_unsupported': return { code: 'wire', detail: '' };
    case 'offload_off': case 'no_endpoint': return { code: 'offload_off', detail: code === 'no_endpoint' ? 'no endpoint' : '' };
    case 'agent_off': case 'agent_not_offloadable': return { code: 'agent_off', detail: '' };
    default: return { code: 'other', detail: code };
  }
}

/** The reason for a fallback from the cluster, from the failure class or the attempts. */
function reasonOfFailure(trail) {
  const f = trail.fallbackReason || (trail.attempts || []).find((a) => LOCAL_PROVIDER.test(a.provider || ''))?.error || '';
  if (f === 'overloaded') return { code: 'busy', detail: '' };
  if (f === 'network_error' || f === 'provider_unavailable' || f === 'timeout') return { code: 'unreachable', detail: f.replace('_', ' ') };
  if ((trail.skipped || []).some((s) => s.kind === 'runtime' && LOCAL_PROVIDER.test(s.provider || ''))) return { code: 'unreachable', detail: 'not reachable' };
  return { code: 'cluster_error', detail: f || '' };
}

/**
 * The session a call came from, as the user sees it: glass's tmux session name
 * (glass-claude-0688), which glass puts at the start of the task id
 * (glass-claude-0688-20261222-110738-df861b). '' for any other task id.
 * @param {string} taskId
 * @returns {string}
 */
export function sessionLabelOf(taskId) {
  const m = /^(glass-[a-z0-9]+-[0-9a-f]{4})-\d{8}-\d{6}-[0-9a-f]{6}$/.exec(String(taskId || ''));
  return m ? m[1] : '';
}

/**
 * The decision for one token_usage row.
 * @param {{provider?: string, model?: string, route_key?: string, route_band?: string, band_source?: string,
 *   offloaded_from?: string, attempt_trail?: string|object, agent?: string, process?: string}} row
 * @returns {{verdict: string, reason: string, reasonText: string, detail: string, requested: 'auto'|'picked'|'',
 *   foreground: boolean}}
 */
export function decisionOf(row = {}) {
  const trail = parseTrail(row.attempt_trail);
  const provider = String(row.provider || '');
  const from = String(row.offloaded_from || '');
  const routeKey = String(row.route_key || '');
  const foreground = routeKey.startsWith('fg-') || String(row.process || '').startsWith('token-adapter-');
  const out = (verdict, r, requested = '') => ({
    verdict,
    reason: verdict === 'demoted' || !r ? '' : r.code,
    reasonText: verdict === 'demoted' || !r ? '' : `${REASONS[r.code] || r.code}${r.detail ? ` — ${r.detail}` : ''}`,
    detail: r?.detail || '',
    requested,
    foreground,
  });

  const skipped = trail.offloadSkipped || '';
  const picked = /^caller chose model "/.test(skipped) || /^caller chose model "/.test(String(trail.classifier || ''));
  // Only the proxy's routes know what the agent asked for (proxy-auto or a pick).
  // A call glass intercepted (process token-adapter-*, also stamped fg-chat/<agent>)
  // carries the agent's own model id either way, so it says nothing.
  const intercepted = /^token-adapter-/.test(String(row.process || ''));
  const requested = picked ? 'picked' : routeKey.startsWith('fg-chat/') && !intercepted ? 'auto' : '';

  if (trail.finalStatus) return out('failed', reasonOfFailure(trail), requested);
  if (picked) return out('picked', reasonOfSentence(skipped || trail.classifier), 'picked');

  // Served locally: demoted (proxy) or offloaded (glass).
  if (trail.target === 'local' || (from && LOCAL_PROVIDER.test(provider))) return out('demoted', null, requested);
  // Meant for the cluster, served by the provider it came from.
  if (from && provider === from) return out('fallback', reasonOfFailure(trail), requested);
  if (trail.fallbackReason) return out('fallback', reasonOfFailure(trail), requested);

  // Claude Code arrives on the Anthropic wire (fg-chat/claude, glass's claude
  // adapter): nothing local speaks it, so it is never a candidate.
  if (routeKey === 'fg-chat/claude' || row.agent === 'claude' || /^token-adapter-claude/.test(String(row.process || ''))) {
    return out('standard', { code: 'transport', detail: '' }, '');
  }
  if (trail.skipCode) {
    // The sentence carries what the code alone does not (too_slow: estimate vs limit; wire: which feature).
    const fromSentence = skipped ? reasonOfSentence(skipped) : null;
    const r = fromSentence && ['too_slow', 'wire'].includes(fromSentence.code) ? fromSentence : reasonOfSkipCode(trail.skipCode);
    return out('standard', r, requested);
  }
  if (skipped) return out('standard', reasonOfSentence(skipped), requested);
  return out('standard', null, requested);
}

/**
 * The decision for a call of an A/B trial. No router decided it: the experiment names the
 * model, so the call is an 'experiment' whoever served it. A call nothing answered stays
 * 'failed'.
 * @param {ReturnType<typeof decisionOf>} decision
 * `trial` is handed on as given: a view shows what else its source knows (the result, the
 * model under test).
 * @param {{ variant: string, label?: string, trial?: number }|null|undefined} trial
 */
export function trialDecision(decision, trial) {
  if (!trial || decision.verdict === 'failed') return decision;
  const detail = [trial.variant, trial.label && `of ${trial.label}`, trial.trial && `(trial ${trial.trial})`].filter(Boolean).join(' ');
  return { ...decision, verdict: 'experiment', reason: 'ab_trial', reasonText: `${REASONS.ab_trial} — ${detail}`, detail, requested: '', foreground: true, trial };
}

/**
 * The calls of each agent's task ids: how many, and when the first and last came.
 * Which task ids are sessions, and what they are called, is the reader's rule.
 * Calls without a task id are left out.
 * @param {Array<{task_id?: string, timestamp: string}>} rows token_usage rows
 * @param {(row: object) => string} groupOf the agent a row is shown under
 * @returns {Array<{group: string, session: string, taskId: string, calls: number, first: string, last: string}>}
 */
export function callsByTask(rows, groupOf) {
  const tasks = new Map();
  for (const row of rows) {
    if (!row.task_id) continue;
    const group = groupOf(row);
    const key = `${group}|${row.task_id}`;
    const t = tasks.get(key);
    if (!t) {
      tasks.set(key, { group, session: sessionLabelOf(row.task_id), taskId: row.task_id, calls: 1, first: row.timestamp, last: row.timestamp });
      continue;
    }
    t.calls += 1;
    if (row.timestamp < t.first) t.first = row.timestamp;
    if (row.timestamp > t.last) t.last = row.timestamp;
  }
  return [...tasks.values()];
}

/**
 * Per-agent (or per-process for background) totals of `rows`, each with its
 * verdict counts and the reasons that kept calls off the cluster, largest first.
 * @param {Array<object>} rows token_usage rows
 */
export function summarizeDecisions(rows = []) {
  const groups = new Map();
  for (const row of rows) {
    const d = row.decision || decisionOf(row);
    const key = d.foreground ? (row.agent || String(row.route_key || '').split('/')[1] || 'unknown') : 'background';
    let g = groups.get(key);
    if (!g) {
      g = { key, foreground: d.foreground, calls: 0, verdicts: Object.fromEntries(VERDICTS.map((v) => [v, 0])), reasons: {} };
      groups.set(key, g);
    }
    g.calls += 1;
    g.verdicts[d.verdict] = (g.verdicts[d.verdict] || 0) + 1;
    if (d.reason && d.verdict !== 'demoted' && d.verdict !== 'experiment') g.reasons[d.reason] = (g.reasons[d.reason] || 0) + 1;
  }
  return [...groups.values()]
    .map((g) => ({
      ...g,
      topReasons: Object.entries(g.reasons).sort((a, b) => b[1] - a[1]).map(([code, n]) => ({ code, text: REASONS[code] || code, n })),
    }))
    .sort((a, b) => (b.foreground - a.foreground) || (b.calls - a.calls));
}
