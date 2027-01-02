// proxy-bridge/decision-index.mjs
//
// The demotion verdict of every call, in memory: what /api/token-usage/decisions counts
// and lists from, for any time range. Judging a call means parsing its trail, and there
// are hundreds of thousands, so a request must not judge them all again.
//
// Kept in blocks of six hours. The newest are read at every request, the others once and
// then every STALE_MS, for rows written late (adapters, imports) or changed (a session id
// filled in). Reading is done a slice at a time with the event loop free in between,
// because the host may be the proxy that carries the agents' traffic.
//
// Only columns and timestamps are relied on: in glass, token_usage is a view that joins
// its own table with coding's, and has no rowid.

import { decisionOf } from './routing-decision.mjs';

export const BLOCK_MS = 6 * 3600_000;
/** How long reading may go on before the event loop gets a turn. */
const SLICE_MS = 15;
/** Calls are written when they end, and adapters follow within minutes: blocks this recent are read each time. */
const HOT_MS = 3600_000;
export const STALE_MS = 30 * 60_000;
const COLUMNS = ['user_hash', 'provider', 'model', 'process', 'agent', 'route_key', 'route_band', 'band_source', 'offloaded_from', 'attempt_trail', 'task_id'];

/** The agent a call is shown under when it is an agent's (the callers put the rest under 'background'). */
export const agentOf = (r) => r.agent || String(r.route_key || '').split('/')[1] || 'unknown';

const blockOf = (t) => Math.floor(t / BLOCK_MS);
const isoOf = (block) => new Date(block * BLOCK_MS).toISOString();
const pause = () => new Promise((resolve) => { setImmediate(resolve); });

/**
 * @param {() => object|null} database the open database that has `token_usage`, a table or a view
 */
export function createDecisionIndex(database, { now = Date.now, sliceMs = SLICE_MS } = {}) {
  let db = null;
  let range = null; // the statement for one block
  let oldest = null; // { block, at }: where the calls begin
  let blocks = new Map(); // block → { at, times, ids, kinds }, oldest call first
  let kindList = [];
  let kindIds = new Map();
  let refreshing = false;

  function open(next) {
    db = next;
    blocks = new Map(); kindList = []; kindIds = new Map(); oldest = null;
    const have = new Set(db.prepare(`SELECT name FROM pragma_table_info('token_usage')`).all().map((c) => c.name));
    range = db.prepare(`SELECT id, timestamp, ${COLUMNS.map((c) => (have.has(c) ? c : `'' AS ${c}`)).join(', ')}
      FROM token_usage WHERE timestamp >= ? AND timestamp < ?`);
  }

  /** Calls with the same agent, verdict, reason, session and writer are one kind. */
  function kindOf(row) {
    const d = decisionOf(row);
    const agent = agentOf(row);
    const key = [agent, d.foreground ? 1 : 0, d.verdict, d.reason, row.task_id || '', row.user_hash].join('\n');
    let id = kindIds.get(key);
    if (id === undefined) {
      id = kindList.length;
      kindIds.set(key, id);
      kindList.push({ agent, taskId: row.task_id || '', userHash: row.user_hash, decision: { verdict: d.verdict, reason: d.reason, foreground: d.foreground } });
    }
    return id;
  }

  /** Read one block anew. The newest block has no end: a clock can be ahead. */
  function read(block, newest) {
    const rows = range.all(isoOf(block), block >= newest ? '~' : isoOf(block + 1));
    rows.sort((a, b) => (a.timestamp < b.timestamp ? -1 : a.timestamp > b.timestamp ? 1 : a.id - b.id));
    blocks.set(block, { at: now(), times: rows.map((r) => r.timestamp), ids: rows.map((r) => r.id), kinds: rows.map(kindOf) });
  }

  /** Read the blocks of `list` that `wanted` still picks; null when done in one slice, else a promise. */
  function readAll(list, wanted, newest, first = false) {
    const mine = db;
    let i = 0;
    const slice = () => {
      const end = performance.now() + sliceMs;
      do { if (i < list.length && wanted(list[i])) read(list[i], newest); i += 1; } while (i < list.length && performance.now() < end);
      return i >= list.length;
    };
    if (!first && slice()) return null;
    return (async () => {
      do { await pause(); } while (db === mine && !slice());
    })();
  }

  return {
    /**
     * Make the calls since `from` (-Infinity: all) available: null when they are already,
     * a promise while older ones are read for the first time.
     */
    ready(from) {
      const current = database();
      if (current !== db) open(current);
      const t = now();
      const newest = blockOf(t);
      const hot = blockOf(t - HOT_MS);
      if (!oldest || t - oldest.at > STALE_MS) {
        const min = db.prepare('SELECT MIN(timestamp) AS m FROM token_usage').get()?.m;
        oldest = { block: min ? blockOf(Date.parse(min) || 0) : newest, at: t };
      }
      const last = Math.max(oldest.block, from === -Infinity ? -Infinity : blockOf(from));
      for (let b = newest; b >= hot; b -= 1) read(b, newest);
      const older = [];
      for (let b = hot - 1; b >= last; b -= 1) older.push(b);
      // Behind the answer, which comes from what is there.
      const stale = older.filter((b) => blocks.has(b) && t - blocks.get(b).at > STALE_MS);
      if (stale.length && !refreshing) {
        refreshing = true;
        readAll(stale, () => true, newest, true).catch(() => {}).finally(() => { refreshing = false; });
      }
      const missing = older.filter((b) => !blocks.has(b));
      return missing.length ? readAll(missing, (b) => !blocks.has(b), newest) : null;
    },
    /** What each kind number stands for. */
    get kinds() { return kindList; },
    /** The calls since `from`, newest first: (kind number, timestamp, id). */
    each(from, visit) {
      const since = from === -Infinity ? '' : new Date(from).toISOString();
      for (const b of [...blocks.keys()].sort((x, y) => y - x)) {
        const { times, ids, kinds } = blocks.get(b);
        for (let i = times.length - 1; i >= 0; i -= 1) {
          if (times[i] < since) return;
          visit(kinds[i], times[i], ids[i]);
        }
      }
    },
  };
}
