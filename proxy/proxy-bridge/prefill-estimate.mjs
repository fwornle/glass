/**
 * How long the offload target needs before the first byte of an answer: the
 * cold prefill of the prompt. A call whose prefill cannot fit its band's
 * "answer within" budget is kept on the provider at once, instead of waiting
 * the whole budget for a timeout and forwarding it anyway.
 *
 * ── The curve ────────────────────────────────────────────────────────────────
 * Measured 2026-12-18 on one NVIDIA RTX PRO 4500 serving qwen3.8-27b (NVFP4)
 * under vLLM, thinking off: 8.7k tokens in 1.8 s, 17k in 4.3 s, 26k in 7.1 s,
 * 52k in 20.4 s. Attention makes prefill superlinear; t = A·k + B·k² (k in
 * thousands of tokens) fits all four points within 0.3 s.
 *
 * ── The scale ────────────────────────────────────────────────────────────────
 * Another server is faster or slower than that box, and a shared one is slower
 * when busy. The curve is multiplied by a scale learned from the target itself:
 *  - a first byte that arrived tells how fast it was (moved toward, not jumped to);
 *  - a first byte far earlier than predicted is a prefix-cache hit the caller could
 *    not know of (a rewound session, a system prompt another session sent), not a
 *    fast server, and is ignored. Of 49 first calls of 4k+ tokens recorded
 *    2026-12-19..23, 46 took 0.97-1.3 x the curve and three cache hits 0.06-0.23 x;
 *    learning from such hits sent a 92k-token prompt to a 60 s timeout. Only
 *    FAST_RUN of them in a row, with no normal one between, mean a faster server;
 *  - a timeout on a prompt big enough for prefill to matter is a lower bound: the
 *    target is at least that slow, and the scale rises to it at once.
 * A timeout on a small prompt says the target was busy or unreachable, not slow
 * at prefill, and teaches nothing.
 *
 * ── A cached prefix ──────────────────────────────────────────────────────────
 * vLLM keeps a prompt's KV blocks (prefix caching): a prompt that extends one the
 * target already holds prefills only its new tokens, and those still attend to
 * the whole context. Its cost is cold(total) − cold(cached): exact for the curve
 * above (A·n + B·((p+n)² − p²)). `cached` is 0 for a prompt the target has not seen.
 */

const A = 0.1696; // seconds per 1k tokens
const B = 0.004282; // seconds per (1k tokens)²
const MIN_SCALE = 0.1;
const MAX_SCALE = 20;
/** Prompts smaller than this answer in about a second either way: their timing is noise. */
const MIN_LEARN_TOKENS = 4000;
/** A timeout teaches only when the predicted prefill was at least this share of the budget. */
const TIMEOUT_LEARN_SHARE = 0.25;
/** How far one observed first byte moves the scale. */
const STEP = 0.3;
/** A first byte earlier than this share of the prediction looks like a cache hit. */
const CACHE_HIT_SHARE = 0.5;
/** This many such first bytes in a row are the server's real speed after all. */
const FAST_RUN = 5;

/** The measured box's cold prefill for `tokens` input tokens, in ms. */
export function coldPrefillMs(tokens) {
  const k = Math.max(0, Number(tokens) || 0) / 1000;
  return (A * k + B * k * k) * 1000;
}

/** The measured box's prefill for `tokens` input tokens of which the first `cached` are cached, in ms. */
export function prefillMsOf(tokens, cached = 0) {
  const t = Math.max(0, Number(tokens) || 0);
  const c = Math.min(t, Math.max(0, Number(cached) || 0));
  return coldPrefillMs(t) - coldPrefillMs(c);
}

const clamp = (s) => Math.min(MAX_SCALE, Math.max(MIN_SCALE, s));

/**
 * One target's prefill model. `scale` 1 = the measured box.
 * @param {{scale?: number}} [o]
 */
export function createPrefillModel({ scale = 1 } = {}) {
  let s = clamp(scale);
  let fastRun = 0;
  return {
    /** Predicted ms to the first byte for a prompt of `tokens`, the first `cached` of them cached. */
    estimateMs: (tokens, cached = 0) => s * prefillMsOf(tokens, cached),
    /** The target sent its first byte `ms` after a prompt of `tokens` (`cached` of them cached) was sent. */
    observe(tokens, ms, cached = 0) {
      if (!(tokens - cached >= MIN_LEARN_TOKENS) || !(ms > 0)) return;
      const seen = ms / prefillMsOf(tokens, cached);
      fastRun = seen < s * CACHE_HIT_SHARE ? fastRun + 1 : 0;
      if (fastRun > 0 && fastRun < FAST_RUN) return;
      s = clamp((1 - STEP) * s + STEP * seen);
    },
    /** No first byte within `budgetMs` for a cold prompt of `tokens`. */
    observeTimeout(tokens, budgetMs) {
      if (!(tokens >= MIN_LEARN_TOKENS) || !(budgetMs > 0)) return;
      if (s * coldPrefillMs(tokens) < budgetMs * TIMEOUT_LEARN_SHARE) return;
      const atLeast = budgetMs / coldPrefillMs(tokens);
      if (atLeast > s) s = clamp(atLeast * 1.1);
    },
    scale: () => s,
  };
}
