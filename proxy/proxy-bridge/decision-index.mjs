// proxy-bridge/decision-index.mjs
//
// The demotion verdict of every call in the token table, in memory: what
// /api/token-usage/decisions counts and lists from, for any time range. Judging a call
// means parsing its trail, and the table holds hundreds of thousands, so each call is
// judged once. The table is read in slices with the event loop free in between, because
// the host may be the proxy that carries the agents' traffic; after that only new rows
// are read, whatever their timestamp (adapters and imports write old ones).
//
// Rows are append-only but for a few backfills (a task id set later); the index is built
// anew every REBUILD_MS to take those in, and at once when rows were deleted.

import { decisionOf } from './routing-decision.mjs';

export const SLICE = 4000;
const REBUILD_MS = 6 * 3600_000;
const COLUMNS = ['provider', 'model', 'process', 'agent', 'route_key', 'route_band', 'band_source', 'offloaded_from', 'attempt_trail', 'task_id'];

/** The agent a call is shown under when it is an agent's (the callers put the rest under 'background'). */
export const agentOf = (r) => r.agent || String(r.route_key || '').split('/')[1] || 'unknown';

function emptyState(db) {
  const have = new Set(db.prepare(`SELECT name FROM pragma_table_info('token_usage')`).all().map((c) => c.name));
  const cols = COLUMNS.map((c) => (have.has(c) ? c : `'' AS ${c}`)).join(', ');
  return {
    db,
    next: db.prepare(`SELECT rowid AS rid, timestamp, ${cols} FROM token_usage WHERE rowid > ? ORDER BY rowid LIMIT ?`),
    // Three parallel arrays, oldest call first: time, rowid, and the kind of call it is.
    times: [], rids: [], kinds: [],
    kindList: [], kindIds: new Map(),
    lastRid: 0, builtAt: 0,
  };
}

/** Calls with the same agent, verdict, reason and session are one kind. */
function kindOf(state, row) {
  const d = decisionOf(row);
  const agent = agentOf(row);
  const key = `${agent}\n${d.foreground ? 1 : 0}\n${d.verdict}\n${d.reason}\n${row.task_id || ''}`;
  let id = state.kindIds.get(key);
  if (id === undefined) {
    id = state.kindList.length;
    state.kindIds.set(key, id);
    state.kindList.push({ agent, taskId: row.task_id || '', decision: { verdict: d.verdict, reason: d.reason, foreground: d.foreground } });
  }
  return id;
}

/** Read one slice; true when the table's end was reached. `sorted` keeps time order while adding. */
function readSlice(state, sorted) {
  const rows = state.next.all(state.lastRid, SLICE);
  for (const row of rows) {
    const t = Date.parse(row.timestamp) || 0;
    const kind = kindOf(state, row);
    let at = state.times.length;
    if (sorted) while (at > 0 && state.times[at - 1] > t) at -= 1;
    if (at === state.times.length) {
      state.times.push(t); state.rids.push(row.rid); state.kinds.push(kind);
    } else {
      state.times.splice(at, 0, t); state.rids.splice(at, 0, row.rid); state.kinds.splice(at, 0, kind);
    }
    state.lastRid = row.rid;
  }
  return rows.length < SLICE;
}

function sortByTime(state) {
  const order = Uint32Array.from(state.times.keys());
  const { times } = state;
  order.sort((a, b) => times[a] - times[b] || a - b);
  for (const name of ['times', 'rids', 'kinds']) {
    const from = state[name];
    state[name] = Array.from(order, (i) => from[i]);
  }
}

/**
 * @param {() => object|null} database the open token table's database
 * @returns {{ ready: () => null|Promise<void> }} `ready()` brings the index up to date: null when that is
 *   done already, a promise while a large table is read for the first time. Then `index.state`.
 */
export function createDecisionIndex(database, { now = Date.now } = {}) {
  let state = null;
  let building = null;
  const pause = () => new Promise((resolve) => { setImmediate(resolve); });

  function build() {
    const fresh = emptyState(database());
    const finish = () => { sortByTime(fresh); fresh.builtAt = now(); state = fresh; };
    if (readSlice(fresh, false)) { finish(); return null; }
    building = (async () => {
      do { await pause(); } while (!readSlice(fresh, false));
      finish();
    })().finally(() => { building = null; });
    return building;
  }

  return {
    get state() { return state; },
    ready() {
      const db = database();
      if (!state || state.db !== db) return building ?? build();
      const max = db.prepare('SELECT MAX(rowid) AS m FROM token_usage').get()?.m ?? 0;
      if (max < state.lastRid) return building ?? build();
      // A rebuild for the backfills runs behind the answer, which comes from the present index.
      if (now() - state.builtAt > REBUILD_MS && !building) build()?.catch(() => {});
      // A large import is taken in slice by slice, by the next requests.
      if (max > state.lastRid) readSlice(state, true);
      return null;
    },
  };
}
