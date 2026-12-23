// proxy-bridge/usage-summary-runner.mjs — feed token-usage summaries to a worker.
//
// createSummaryRunner({ dbPath }) returns `summarize(opts) → Promise<string>`:
// the same result as getSummary(handle, opts), as JSON text, computed on a
// worker thread (usage-summary-worker.mjs) so the caller's event loop — the
// proxy's, which routes every LLM call — stays free while it runs.
//
// One worker, started on the first call and kept: requests queue on it in
// order. A request that runs past `timeoutMs` fails, and the worker is
// replaced, since a query that long is still occupying it. A worker that dies
// fails what it was holding and is replaced on the next call.
import { Worker } from 'node:worker_threads';

export function createSummaryRunner({ dbPath, timeoutMs = 120_000, workerUrl = new URL('./usage-summary-worker.mjs', import.meta.url) } = {}) {
  if (!dbPath) throw new Error('createSummaryRunner: dbPath is required');
  let worker = null;
  let nextId = 1;
  const pending = new Map(); // id → { resolve, reject, timer }

  function failAll(err) {
    for (const [id, p] of pending) {
      clearTimeout(p.timer);
      p.reject(err);
      pending.delete(id);
    }
  }

  /** Stop `w`; the promise resolves once its thread, and with it its DB handle, is gone. */
  function retire(w, err) {
    if (worker !== w) return undefined;
    worker = null;
    failAll(err);
    return w.terminate().catch(() => {});
  }

  function ensureWorker() {
    if (worker) return worker;
    const w = new Worker(workerUrl, { workerData: { dbPath } });
    w.unref(); // never what keeps the process alive
    w.on('message', ({ id, ok, body, error }) => {
      const p = pending.get(id);
      if (!p) return;
      pending.delete(id);
      clearTimeout(p.timer);
      if (ok) p.resolve(body);
      else p.reject(new Error(error || 'summary worker failed'));
    });
    w.on('error', (err) => retire(w, err));
    w.on('exit', (code) => retire(w, new Error(`summary worker exited (code ${code})`)));
    worker = w;
    return w;
  }

  function summarize(opts = {}) {
    const w = ensureWorker();
    const id = nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        retire(w, new Error(`token-usage summary took longer than ${timeoutMs} ms`));
      }, timeoutMs);
      timer.unref?.();
      pending.set(id, { resolve, reject, timer });
      w.postMessage({ id, opts });
    });
  }

  /**
   * Stop the worker. Await it before deleting or replacing the DB files: until the
   * thread has ended it holds them open, and Windows refuses to delete an open file.
   */
  summarize.close = async () => {
    const w = worker;
    if (w) await retire(w, new Error('summary runner closed'));
  };
  return summarize;
}
