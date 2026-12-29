// proxy-bridge/usage-api.mjs
//
// The read endpoints the dashboard polls: token-usage summary / cost / recent
// and the per-run context breakdown + context turns. Shared by server.mjs and
// glass's daemon; neither routes nor forwards anything.

import { getSummary, getRecent, getCost, getAccounts, accountOf } from '../dist/token-usage.js';
import { callsByTask, decisionOf, sessionLabelOf, summarizeDecisions, trialDecision, VERDICTS, VERDICT_TEXT, REASONS } from './routing-decision.mjs';

const json = (res, status, body) => {
  res.writeHead(status, { 'Content-Type': 'application/json' });
  return res.end(typeof body === 'string' ? body : JSON.stringify(body));
};
const dbMissing = (res) => json(res, 503, { error: 'token-usage DB not initialized' });
const at = (req, route) => req.url === route || req.url?.startsWith(`${route}?`);

// scope = fg | bg | both (default). Restricts EVERY aggregate to one side of the
// foreground/background split, so the headline, the breakdowns and the stacked
// series always describe the same set of rows. An unrecognised value falls back
// to `both` rather than 400-ing: this is a view filter, and refusing to render is
// a worse answer than rendering everything.
const scopeOf = (url) => {
  const raw = url.searchParams.get('scope');
  return raw === 'fg' || raw === 'bg' ? raw : 'both';
};

/**
 * @param {{ tokenDb: () => object|null, measurement: object,
 *           accounts?: { excluded: () => string[], setExcluded?: (list: string[]) => void } }} deps
 *   tokenDb returns the live handle (null while the DB is unavailable → 503).
 *   accounts is the host's saved "which accounts count" selection (coding: the
 *   proxy's cost settings; glass: ~/.glass/cost.json). Without it nothing is
 *   excluded and the selection is read-only.
 *   summarize, when given, computes /api/token-usage/summary off this thread:
 *   (opts) → Promise<JSON text> (usage-summary-runner.mjs). Without it the
 *   summary is computed inline, as before — a host whose event loop serves
 *   nothing time-critical can leave it out.
 * @returns {(req, res) => boolean} serves a read and returns true, or returns false
 */
/**
 * What the row list says about a trial's call besides its decision: which call of its trial
 * it is (counted over the whole trial, not the window), the time to its first token, and its
 * tool calls and thinking tokens where the table has them.
 * @returns {(row: object) => object|undefined}
 */
function trialCallsOf(db, cols, rows) {
  const keyOf = (r) => `${r.task_id}\n${r.timestamp}\n${r.id}`;
  const facts = new Map();
  const col = (c) => (cols.has(c) ? c : `NULL AS ${c}`);
  // One query for all of them: a collapsed list can name every trial of the window, and on
  // a table without an index on task_id each query reads all of it.
  const tasks = [...new Set(rows.filter((r) => r.decision.trial).map((r) => r.task_id))];
  if (tasks.length) {
    const calls = db.prepare(`SELECT id, timestamp, task_id, ${col('ttft_ms')}, ${col('tool_calls')}, ${col('reasoning_tokens')}
      FROM token_usage WHERE task_id IN (${tasks.map(() => '?').join(', ')}) ORDER BY timestamp, id`).all(...tasks);
    const count = new Map();
    for (const c of calls) count.set(c.task_id, (count.get(c.task_id) ?? 0) + 1);
    const n = new Map();
    for (const c of calls) {
      n.set(c.task_id, (n.get(c.task_id) ?? 0) + 1);
      facts.set(keyOf(c), {
        n: n.get(c.task_id), of: count.get(c.task_id), ttftMs: c.ttft_ms ?? null, toolCalls: c.tool_calls ?? null, reasoningTokens: c.reasoning_tokens ?? null,
      });
    }
  }
  return (r) => (r.decision.trial ? facts.get(keyOf(r)) : undefined);
}

export function createUsageApi({ tokenDb, measurement, accounts, summarize, policy, abTrials }) {
  const savedExcluded = () => {
    try { return (accounts?.excluded() ?? []).map(accountOf).filter(Boolean); } catch { return []; }
  };
  // The saved selection applies to every read by default, so every consumer —
  // dashboard, status line, coordinator — sees the same filtered data without
  // having to know the setting. `?exclude=a,b` overrides it for one request, and
  // a bare `?exclude=` asks for everything.
  const excludeOf = (url) => (url.searchParams.has('exclude')
    ? url.searchParams.get('exclude').split(',').map((a) => accountOf(a)).filter(Boolean)
    : savedExcluded());

  // The calls of A/B trials, by task id (glass); none where nothing runs trials.
  const trialsNow = () => { try { return abTrials?.() ?? null; } catch { return null; } };

  return function handleUsageRead(req, res) {
    // The account selection: GET lists every account with rows (unfiltered, so a
    // hidden one can be switched back on) and the excluded ones; PUT saves them.
    if (at(req, '/api/token-usage/accounts')) {
      const handle = tokenDb();
      if (!handle?.db) { dbMissing(res); return true; }
      const view = () => ({ accounts: getAccounts(handle), excluded: savedExcluded(), writable: Boolean(accounts?.setExcluded) });
      if (req.method === 'GET') { json(res, 200, view()); return true; }
      if (req.method === 'PUT') {
        if (!accounts?.setExcluded) { json(res, 405, { error: 'this host has no writable account selection' }); return true; }
        let body = '';
        req.on('data', (c) => { body += c; });
        req.on('end', () => {
          try {
            const list = JSON.parse(body || '{}').excluded;
            if (!Array.isArray(list) || !list.every((a) => typeof a === 'string')) {
              return json(res, 400, { error: 'body must be { "excluded": ["<account>", …] }' });
            }
            accounts.setExcluded([...new Set(list.map(accountOf).filter(Boolean))]);
            json(res, 200, view());
          } catch (err) {
            json(res, 400, { error: err.message });
          }
        });
        return true;
      }
      return false;
    }

    if (req.method !== 'GET') return false;

    if (req.url?.startsWith('/api/token-usage/summary')) {
      const handle = tokenDb();
      if (!handle) { dbMissing(res); return true; }
      try {
        const url = new URL(req.url, 'http://localhost');
        // `hours=all` is a sentinel for "everything in the DB" — picks a
        // 10-year window which trivially covers the full retained history.
        // Anything else parses as an integer (defaulting to 24h).
        const hoursParam = url.searchParams.get('hours') || '24';
        const hours = hoursParam === 'all' ? 10 * 365 * 24 : parseInt(hoursParam, 10);
        // bucketMinutes is optional — if omitted, getSummary scales the bucket
        // size to the window so the timeline series stays under ~500 rows.
        const bucketRaw = url.searchParams.get('bucketMinutes');
        const bucketMinutes = bucketRaw ? parseInt(bucketRaw, 10) : undefined;
        // cells=1 adds the priceable bucket × process × provider × model table
        // the dashboard's €/$ view needs; off by default (see SummaryCell).
        const cells = url.searchParams.get('cells') === '1';
        const opts = { hours, bucketMinutes, scope: scopeOf(url), cells, exclude: excludeOf(url) };
        if (summarize) {
          summarize(opts).then(
            (body) => json(res, 200, body),
            (err) => { if (!res.headersSent) json(res, 500, { error: err.message }); },
          );
          return true;
        }
        json(res, 200, getSummary(handle, opts));
      } catch (err) {
        json(res, 500, { error: err.message });
      }
      return true;
    }

    if (req.url?.startsWith('/api/token-usage/cost')) {
      const handle = tokenDb();
      if (!handle?.db) { dbMissing(res); return true; }
      try {
        const url = new URL(req.url, 'http://localhost');
        json(res, 200, getCost(handle, { months: parseInt(url.searchParams.get('months') || '6', 10), exclude: excludeOf(url), byDay: url.searchParams.get('by') === 'day' }));
      } catch (err) {
        json(res, 500, { error: err.message });
      }
      return true;
    }

    // Demotion decisions: one verdict + one reason per call (routing-decision.mjs),
    // what both dashboards show for "was this demoted, and if not, why not?". The
    // summary covers the whole window; `rows` are the newest `limit` that pass the
    // filters; `sessions` counts every call that passes them, listed or not, and
    // ignores ?session= so a reader can offer the others while one is selected. ?hours=24 &agent=pi &verdict=standard &kind=fg|bg|all &except=transport
    // &session=<label|raw task id> &limit=200
    // &trials=collapsed lists an A/B trial as its newest call alone, so that one trial's
    // hundreds of calls do not fill the page; ?session=<its task id> lists them.
    if (at(req, '/api/token-usage/decisions')) {
      const handle = tokenDb();
      if (!handle?.db) { dbMissing(res); return true; }
      try {
        const url = new URL(req.url, 'http://localhost');
        const hours = Math.min(24 * 90, Math.max(1, parseInt(url.searchParams.get('hours') || '24', 10) || 24));
        const limit = Math.min(1000, Math.max(1, parseInt(url.searchParams.get('limit') || '200', 10) || 200));
        const agent = url.searchParams.get('agent') || '';
        const verdict = url.searchParams.get('verdict') || '';
        const kind = url.searchParams.get('kind') || 'all';
        // One session only: the short label (sessionLabelOf) or the raw task id —
        // rows started before the label existed carry the id, not a name.
        const session = url.searchParams.get('session') || '';
        // Reason codes whose calls the row list leaves out (the summary keeps them):
        // `except=transport` hides Claude Code turns, which can never be demoted.
        const except = new Set((url.searchParams.get('except') || '').split(',').filter(Boolean));
        const since = new Date(Date.now() - hours * 3600_000).toISOString();
        // task_id names the session (sessionLabelOf); conversation_key / call_kind
        // are read alongside it. Older tables may not have these columns.
        const cols = new Set(handle.db.prepare(`SELECT name FROM pragma_table_info('token_usage')`).all().map((c) => c.name));
        const trials = trialsNow();
        const all = handle.db.prepare(`
          SELECT id, timestamp, provider, model, process, agent, route_key, route_band, band_source,
                 offloaded_from, attempt_trail, input_tokens, output_tokens, cache_read_tokens, latency_ms,
                 ${cols.has('task_id') ? 'task_id' : "'' AS task_id"},
                 ${cols.has('conversation_key') ? 'conversation_key' : "'' AS conversation_key"},
                 ${cols.has('call_kind') ? 'call_kind' : "'' AS call_kind"}
          FROM token_usage WHERE timestamp >= ? ORDER BY timestamp DESC
        `).all(since).map((r) => ({ ...r, decision: trialDecision(decisionOf(r), trials?.get(r.task_id)) }));
        const groupOf = (r) => (r.decision.foreground ? (r.agent || String(r.route_key || '').split('/')[1] || 'unknown') : 'background');
        const matching = all.filter((r) => (kind === 'fg' ? r.decision.foreground : kind === 'bg' ? !r.decision.foreground : true)
          && (!agent || groupOf(r) === agent)
          && (!verdict || r.decision.verdict === verdict)
          && !except.has(r.decision.reason));
        const picked = session
          ? matching.filter((r) => sessionLabelOf(r.task_id) === session || (r.task_id || '') === session)
          : matching;
        const seen = new Set();
        const shown = url.searchParams.get('trials') === 'collapsed'
          ? picked.filter((r) => !r.decision.trial || (!seen.has(r.task_id) && seen.add(r.task_id)))
          : picked;
        const listed = shown.slice(0, limit);
        const trialCall = trialCallsOf(handle.db, cols, listed);
        let pol = null;
        try { pol = policy ? policy() : null; } catch { /* the calls still answer */ }
        json(res, 200, {
          window: { hours, since },
          policy: pol,
          legend: { verdicts: VERDICTS.map((v) => ({ verdict: v, text: VERDICT_TEXT[v] })), reasons: REASONS },
          summary: summarizeDecisions(all),
          total: shown.length,
          sessions: callsByTask(matching, groupOf),
          rows: listed.map((r) => ({
            id: r.id, timestamp: r.timestamp, group: groupOf(r), session: sessionLabelOf(r.task_id), taskId: r.task_id || '',
            process: r.process, routeKey: r.route_key,
            band: r.route_band, bandSource: r.band_source, provider: r.provider, model: r.model,
            inputTokens: r.input_tokens, outputTokens: r.output_tokens, cacheReadTokens: r.cache_read_tokens, latencyMs: r.latency_ms,
            // the raw ids of the session the call belongs to — lets a view spot a context drop (compaction) within it
            conversationKey: r.conversation_key || '', callKind: r.call_kind || '',
            ...r.decision, trialCall: trialCall(r), trail: r.attempt_trail || '',
          })),
        });
      } catch (err) {
        json(res, 500, { error: err.message });
      }
      return true;
    }

    if (req.url?.startsWith('/api/token-usage/recent')) {
      const handle = tokenDb();
      if (!handle) { dbMissing(res); return true; }
      try {
        const url = new URL(req.url, 'http://localhost');
        const limit = parseInt(url.searchParams.get('limit') || '50', 10);
        // Optional ?process=<name> filter — applied in-memory after getRecent.
        // Used by the health coordinator to find the last successful call for
        // a specific cognitive process (e.g. observation-writer) without
        // adding a SQL-level filter; widening the limit covers the case where
        // a busier process dominates the global tail.
        const processFilter = url.searchParams.get('process');
        const recent = getRecent(handle, { limit: processFilter ? Math.max(limit, 200) : limit, scope: scopeOf(url), exclude: excludeOf(url) });
        if (processFilter) recent.data = recent.data.filter((r) => r.process === processFilter).slice(0, limit);
        // The demotion verdict on every row, so a call list can show it without
        // reading the trail itself (routing-decision.mjs).
        const trials = trialsNow();
        for (const r of recent.data) {
          const d = trialDecision(decisionOf(r), trials?.get(r.task_id));
          r.verdict = d.verdict;
          r.verdict_reason = d.reasonText;
        }
        json(res, 200, recent);
      } catch (err) {
        json(res, 500, { error: err.message });
      }
      return true;
    }

    // Phase 78: captured context-window breakdown (real per-category bytes +
    // prompt-cache boundary). With ?task_id=<id> → that measured RUN's own
    // captured buffer; without → the latest live-session capture.
    if (at(req, '/api/context-breakdown')) {
      try {
        const u = new URL(req.url, 'http://localhost');
        json(res, 200, measurement.readBreakdown(u.searchParams.get('task_id')));
      } catch (err) {
        json(res, 404, { error: 'no context breakdown captured for this run yet', detail: err.message });
      }
      return true;
    }

    // Phase 84-04 (D-10): per-turn context array for one measured run.
    // Graceful-empty ({ contextTurns: [] }) on a missing / partly-written file or
    // a traversal task_id — NEVER 500 (the UI polls this during a live run).
    if (at(req, '/api/context-turns')) {
      try {
        const u = new URL(req.url, 'http://localhost');
        json(res, 200, { contextTurns: measurement.readContextTurns(u.searchParams.get('task_id')) });
      } catch {
        json(res, 200, { contextTurns: [] });
      }
      return true;
    }

    return false;
  };
}
