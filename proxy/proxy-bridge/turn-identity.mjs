// proxy-bridge/turn-identity.mjs
//
// Which CONVERSATION a call belongs to, and which TURN of it.
//
// ── Why this exists ──────────────────────────────────────────────────────────
// token_usage records one row per LLM call. An agentic turn is several calls,
// and nothing on the row said which ones belonged together. Measured on a real
// pi turn (2026-09-01, "what is this repo about?"), the two rows were:
//
//   13:10:25  band small   local-server/qwen3-27b        offloaded from gh-copilot
//   13:10:31  band medium  gh-copilot/claude-sonnet-4.6  offload declined
//
// Same turn, two providers, and no column joined them. The only conversation-ish
// field was prompt_preview — the FIRST user message — which is stable for a
// whole session and therefore cannot separate turn 1 from turn 7. So the answer
// to "why did half my question run locally?" had to be reconstructed by hand
// from timestamps, which is exactly the guessing the routing columns exist to
// end.
//
// ── Why the turn index counts messages rather than being handed to us ────────
// No agent sends a turn number. pi, opencode and copilot all speak plain
// OpenAI chat-completions, where the entire conversation is re-sent on every
// call — so the turn is derivable from the request and needs no client change,
// which is the only reason this is cheap enough to do at all.
//
// The count is of USER messages that are not tool results. That distinction is
// the whole trick: within one agentic loop the assistant/tool messages grow
// while the user messages do not, so the index holds still across every step of
// a turn and moves exactly once per human prompt.
//
// ── The Anthropic wire is why toolMeta() is imported rather than reimplemented
// On the OpenAI wire a tool result is `role: 'tool'` and counting `role ===
// 'user'` would be enough. On the Anthropic wire a tool result comes back as a
// `role: 'user'` message whose content holds a tool_result block — so the naive
// count would increment on every hop of a claude turn and put each call in a
// turn of its own. context-turns.mjs already resolves both wires; a second
// implementation here would be a second thing to keep in step.
//
// ── Foreground only, and the caller enforces it ──────────────────────────────
// These helpers key whatever they are given; server.mjs calls them ONLY for
// fg-chat routes. A turn is a property of a conversation, and a background
// service does not have one — it sends system+prompt, gets an answer, and never
// continues. Every such call hashes to the same conversation and counts one
// user message, so keying them merges separate jobs into a turn that never
// happened: three independent bg-auto-measure-title runs, which re-send an
// identical prompt, rendered as "turn 1, 3 calls" the first time this shipped
// unrestricted. Background rows keep '' / 0 and read as "no turn recorded".
//
// PURE — no env, no I/O, no clock, no logging. Never throws: every helper
// degrades to the column DEFAULT ('' / 0), which the reader is required to
// treat as "not recorded" rather than as a real turn. Wired in server.mjs at
// the two logTokenCall sites, tested directly.

import crypto from 'node:crypto';
import { toolMeta } from './context-turns.mjs';

/** Longest prefix of a message we hash. Enough to separate conversations. */
const KEY_SAMPLE_BYTES = 2000;

/**
 * A stable id for the conversation this request belongs to.
 *
 * Derived from what does not change as a conversation grows: the agent, its
 * system prompt, and the opening user message. Every later call re-sends all
 * three verbatim, so each call of each turn hashes to the same key.
 *
 * ── A hash, deliberately ────────────────────────────────────────────────────
 * The column groups rows; it is never displayed and never needs to be read
 * back. Storing the text would put a second copy of the opening prompt on every
 * row of a table that grows by thousands a day, for no gain — prompt_preview
 * already holds that text once. 12 hex chars is 48 bits: at the scale of one
 * machine's conversations a collision is not a practical concern, and the cost
 * of one would be two conversations drawn as one, not a wrong routing decision.
 *
 * @param {Array} messages the request's messages, either wire
 * @param {string} [agent] the calling agent ('pi', 'opencode', …)
 * @returns {string} 12 hex chars, or '' when there is nothing to key on
 */
export function conversationKey(messages, agent = '') {
  try {
    const msgs = Array.isArray(messages) ? messages : [];
    const firstSystem = msgs.find(m => m?.role === 'system');
    const firstUser = msgs.find(m => m?.role === 'user' && !toolMeta(m));

    // No opening user message means no conversation to identify. Hashing the
    // system prompt alone would collapse every session of one agent onto a
    // single key, which is worse than admitting we do not know.
    if (!firstUser) return '';

    const parts = [
      String(agent || ''),
      flatten(firstSystem?.content).slice(0, KEY_SAMPLE_BYTES),
      flatten(firstUser.content).slice(0, KEY_SAMPLE_BYTES),
    ];
    return crypto.createHash('sha256').update(parts.join('\0')).digest('hex').slice(0, 12);
  } catch {
    return '';
  }
}

/**
 * The header that keeps a conversation on one server when several serve the same
 * model: a router in front of them hashes it to a server, whose prefix cache then
 * holds the earlier turns. Without it a turn may land on another server and have
 * its whole history read in again (~20 s for 52K tokens on an RTX PRO 4500).
 *
 * Sent to self-hosted targets only. The value is conversationKey's hash, so it
 * carries no text. {} when there is nothing to key on: the router then balances.
 *
 * @param {string} key conversationKey()
 * @returns {Record<string, string>}
 */
export function sessionHeader(key) {
  return key ? { 'x-session-id': key } : {};
}

/**
 * Which turn of the conversation this call is part of. 1-based.
 *
 * Counts user messages that are NOT tool results — see the header for why the
 * exclusion is the load-bearing part.
 *
 * Returns 0 for "not recorded", never for a real turn, so a reader can tell a
 * row written before this existed (or by a caller that sends no messages) from
 * the first turn of a conversation. Same contract routing_source established
 * for chain_position: an absence must not be able to impersonate an
 * observation.
 *
 * @param {Array} messages the request's messages, either wire
 * @returns {number} 1-based turn index, or 0 when unknown
 */
export function userTurnIndex(messages) {
  try {
    const msgs = Array.isArray(messages) ? messages : [];
    let n = 0;
    for (const m of msgs) {
      if (m?.role === 'user' && !toolMeta(m)) n += 1;
    }
    return n;
  } catch {
    return 0;
  }
}

/**
 * Both fields at once, in the shape logTokenCall takes.
 *
 * A single call site is what keeps the two in step: a row with a
 * conversation_key but no turn_index groups into a conversation that cannot be
 * split into turns, which is a worse view than either field alone would give.
 * So an unusable conversation also reports turn 0.
 *
 * @param {Array} messages
 * @param {string} [agent]
 * @returns {{ conversation_key: string, turn_index: number }}
 */
export function turnIdentity(messages, agent = '') {
  const key = conversationKey(messages, agent);
  return {
    conversation_key: key,
    turn_index: key ? userTurnIndex(messages) : 0,
  };
}

/**
 * What was asked in THIS turn — the last user message that is not a tool result.
 *
 * ── Why the LAST one, when conversationKey uses the first ────────────────────
 * The two want opposite things and it would be a bug to make them agree. The
 * key must not move as a conversation grows, so it takes the opening message.
 * A label must describe the turn it is on, so it takes the current one. Using
 * the first for both is what made every turn of a session display the session's
 * opening prompt — turn 7 captioned with turn 1's question.
 *
 * For a background service the two are the SAME message: its request is
 * [system, user] and there is never a second turn. So this changes nothing for
 * the overwhelming majority of rows, and everything for the foreground ones.
 *
 * ── Bounded on purpose ──────────────────────────────────────────────────────
 * Returns at most `maxChars` so the caller can run a redaction pass over a
 * bounded string. The redactor is a 27-pattern regex set that has wedged a
 * process on unbounded input before; the caller truncates to a display length
 * only AFTER redacting, so a secret straddling the display boundary is still
 * caught rather than half-stored.
 *
 * @param {Array} messages the request's messages, either wire
 * @param {number} [maxChars] bound on the returned string
 * @returns {string} whitespace-collapsed text, or '' when there is none
 */
export function turnPromptText(messages, maxChars = 500) {
  try {
    const msgs = Array.isArray(messages) ? messages : [];
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      // toolMeta() is what keeps an Anthropic tool_result — which arrives as a
      // role:'user' message — from being captioned as the user's question. That
      // would be both useless and a far larger disclosure than the prompt.
      if (m?.role !== 'user' || toolMeta(m)) continue;
      const text = flatten(m.content).replace(/\s+/g, ' ').trim();
      if (text) return text.slice(0, maxChars);
    }
    return '';
  } catch {
    return '';
  }
}

/**
 * Message content as a single string, for hashing.
 *
 * Content is a string on the OpenAI wire and an array of typed blocks on the
 * Anthropic one; both must reduce to the same shape or a claude conversation
 * would rekey on its first structured message.
 */
function flatten(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map(b => (typeof b === 'string' ? b : typeof b?.text === 'string' ? b.text : ''))
      .join(' ');
  }
  return '';
}
