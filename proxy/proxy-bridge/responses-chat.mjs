// proxy-bridge/responses-chat.mjs
//
// The Responses API spoken to a target that only has chat/completions: the request
// as a chat body, the target's answer as Responses events. The Copilot CLI calls
// some models (mai-code-2-flash, gpt-5.x) on /responses only, so without this none
// of its agent turns can be offloaded.
//
// Function tools map one to one. A `custom` (freeform) tool — Copilot's apply_patch
// — has no chat form: the target gets a function with one string argument, `input`,
// and its call goes back as the custom_tool_call the agent expects.
//
// What chat cannot express (a hosted tool such as web_search, a stored
// conversation, an input file) is named by responsesUnsupported(); such a call
// stays on its provider.
import { randomUUID } from 'node:crypto';
import { functionCallItemId, responsesToChatBody } from './shim-tools.mjs';

const TOOL_TYPES = new Set(['function', 'custom']);
const ITEM_TYPES = new Set(['message', 'reasoning', 'function_call', 'function_call_output', 'custom_tool_call', 'custom_tool_call_output']);
const PART_TYPES = new Set(['input_text', 'output_text', 'input_image', 'refusal']);

const list = (v) => (Array.isArray(v) ? v : []);

/** The names of a request's freeform tools. */
export const customToolNames = (body) => new Set(list(body?.tools).filter((t) => t?.type === 'custom').map((t) => t.name));

/**
 * What in a Responses request has no chat/completions form ('' when all of it has).
 * @param {any} body
 * @returns {string}
 */
export function responsesUnsupported(body) {
  if (body?.previous_response_id) return 'previous_response_id';
  if (body?.conversation) return 'conversation';
  if (body?.background === true) return 'background';
  for (const t of list(body?.tools)) if (!TOOL_TYPES.has(t?.type)) return `tool type ${t?.type || 'unknown'}`;
  for (const item of list(body?.input)) {
    const type = item?.type || (item?.role ? 'message' : 'unknown');
    if (!ITEM_TYPES.has(type)) return `input item ${type}`;
    const parts = type === 'message' ? item.content : /_output$/.test(type) ? item.output : null;
    for (const p of list(parts)) if (!PART_TYPES.has(p?.type)) return `input part ${p?.type || 'unknown'}`;
  }
  return '';
}

/** A freeform tool as a function with the one string argument `input`; its grammar moves into the description. */
function customAsFunction(tool) {
  const grammar = tool.format?.type === 'grammar' && tool.format.definition
    ? `\n\n\`input\` must match this ${tool.format.syntax || ''} grammar:\n${tool.format.definition}` : '';
  return {
    type: 'function',
    name: tool.name,
    description: `${tool.description || ''}\n\nPass the tool's whole text, unescaped by any other format, as the string argument \`input\`.${grammar}`.trim(),
    parameters: { type: 'object', properties: { input: { type: 'string' } }, required: ['input'], additionalProperties: false },
  };
}

/** tool_choice in the chat spelling; a form chat does not have becomes 'auto'. */
function chatToolChoice(choice) {
  if (typeof choice === 'string') return choice;
  if ((choice?.type === 'function' || choice?.type === 'custom') && choice.name) return { type: 'function', function: { name: choice.name } };
  return 'auto';
}

/** `text.format` as `response_format`; undefined for plain text. */
function responseFormat(format) {
  if (format?.type === 'json_object') return { type: 'json_object' };
  if (format?.type !== 'json_schema') return undefined;
  return { type: 'json_schema', json_schema: { name: format.name || 'response', schema: format.schema || {}, ...(format.strict !== undefined ? { strict: format.strict } : {}) } };
}

/** A Responses request as the chat/completions request that asks the same. */
export function responsesAsChat(body) {
  const chat = responsesToChatBody({
    ...body,
    tools: Array.isArray(body?.tools) ? body.tools.map((t) => (t?.type === 'custom' ? customAsFunction(t) : t)) : undefined,
    input: Array.isArray(body?.input) ? body.input.map((item) => {
      if (item?.type === 'custom_tool_call') {
        return { type: 'function_call', call_id: item.call_id, name: item.name, arguments: JSON.stringify({ input: item.input ?? '' }) };
      }
      if (item?.type === 'custom_tool_call_output') return { ...item, type: 'function_call_output' };
      return item;
    }) : body?.input,
  });
  // One system message: some chat templates (Qwen's) refuse a second one.
  const { messages } = chat;
  const lead = messages.findIndex((m) => m.role !== 'system');
  const system = messages.slice(0, lead < 0 ? messages.length : lead);
  if (system.length > 1) {
    const text = (c) => (typeof c === 'string' ? c : list(c).map((p) => p?.text || '').join('\n'));
    chat.messages = [{ role: 'system', content: system.map((m) => text(m.content)).join('\n\n') }, ...messages.slice(system.length)];
  }
  const format = responseFormat(body?.text?.format);
  return {
    ...chat,
    ...(chat.tool_choice !== undefined ? { tool_choice: chatToolChoice(chat.tool_choice) } : {}),
    ...(typeof body?.parallel_tool_calls === 'boolean' && chat.tools?.length ? { parallel_tool_calls: body.parallel_tool_calls } : {}),
    ...(body?.max_output_tokens ? { max_tokens: body.max_output_tokens } : {}),
    ...(typeof body?.temperature === 'number' ? { temperature: body.temperature } : {}),
    ...(typeof body?.top_p === 'number' ? { top_p: body.top_p } : {}),
    ...(format ? { response_format: format } : {}),
  };
}

/** chat usage in the Responses spelling (input_tokens includes the cached ones on both wires). */
function responsesUsage(u) {
  if (!u || typeof u !== 'object') return null;
  const input = u.prompt_tokens ?? 0;
  const output = u.completion_tokens ?? 0;
  return {
    input_tokens: input,
    input_tokens_details: { cached_tokens: u.prompt_tokens_details?.cached_tokens ?? 0 },
    output_tokens: output,
    output_tokens_details: { reasoning_tokens: u.completion_tokens_details?.reasoning_tokens ?? 0 },
    total_tokens: u.total_tokens ?? input + output,
  };
}

/** The text a freeform call carries: its `input` argument, or the arguments as sent when they are not that JSON. */
function customInput(args) {
  try {
    const v = JSON.parse(args);
    if (typeof v?.input === 'string') return v.input;
  } catch { /* the model wrote the text itself */ }
  return args;
}

/**
 * Builds the Responses events of one answer from its chat deltas. Reasoning text
 * is left out: Responses carries reasoning as an item the provider encrypted, and
 * the agent would send a made-up one back to that provider on a later turn.
 */
function createAnswer(request) {
  const custom = customToolNames(request);
  const id = `resp_${randomUUID().replace(/-/g, '')}`;
  const createdAt = Math.floor(Date.now() / 1000);
  const output = [];
  const calls = new Map(); // chat tool-call index → { item, index, args }
  let seq = 0;
  let model = '';
  let usage = null;
  let finish = '';
  let message = null; // { item, index, text } while open
  let started = false;

  const event = (type, fields) => ({ type, sequence_number: seq++, ...fields });
  const response = (status, extra = {}) => ({
    id, object: 'response', created_at: createdAt, status, error: null, incomplete_details: null,
    model: model || request?.model || '', output: status === 'in_progress' ? [] : output,
    parallel_tool_calls: request?.parallel_tool_calls !== false, tool_choice: request?.tool_choice ?? 'auto', tools: request?.tools ?? [],
    store: false, usage: responsesUsage(usage), ...extra,
  });
  const start = () => {
    if (started) return [];
    started = true;
    return [event('response.created', { response: response('in_progress') }), event('response.in_progress', { response: response('in_progress') })];
  };
  const add = (item) => { output.push(item); return output.length - 1; };

  const closeMessage = () => {
    if (!message) return [];
    const { item, index, text } = message;
    message = null;
    const part = { type: 'output_text', text, annotations: [] };
    Object.assign(item, { status: 'completed', content: [part] });
    const at = { item_id: item.id, output_index: index, content_index: 0 };
    return [
      event('response.output_text.done', { ...at, text }),
      event('response.content_part.done', { ...at, part }),
      event('response.output_item.done', { output_index: index, item }),
    ];
  };
  const addText = (text) => {
    const out = [];
    if (!message) {
      const item = { id: `msg_${randomUUID().replace(/-/g, '')}`, type: 'message', role: 'assistant', status: 'in_progress', content: [] };
      message = { item, index: add(item), text: '' };
      out.push(
        event('response.output_item.added', { output_index: message.index, item: { ...item } }),
        event('response.content_part.added', { item_id: item.id, output_index: message.index, content_index: 0, part: { type: 'output_text', text: '', annotations: [] } }),
      );
    }
    message.text += text;
    out.push(event('response.output_text.delta', { item_id: message.item.id, output_index: message.index, content_index: 0, delta: text }));
    return out;
  };
  const addCall = (tc, position) => {
    const out = [];
    const key = tc?.index ?? position;
    let call = calls.get(key);
    if (!call) {
      out.push(...closeMessage());
      const callId = tc?.id || `call_${randomUUID().replace(/-/g, '')}`;
      const name = tc?.function?.name || '';
      const itemId = functionCallItemId(undefined, callId, key);
      const item = custom.has(name)
        ? { id: itemId.replace(/^fc_/, 'ctc_'), type: 'custom_tool_call', status: 'in_progress', call_id: callId, name, input: '' }
        : { id: itemId, type: 'function_call', status: 'in_progress', call_id: callId, name, arguments: '' };
      call = { item, index: add(item), args: '' };
      calls.set(key, call);
      out.push(event('response.output_item.added', { output_index: call.index, item: { ...item } }));
    }
    const raw = tc?.function?.arguments;
    const more = typeof raw === 'string' ? raw : raw == null ? '' : JSON.stringify(raw);
    if (more) {
      call.args += more;
      // A freeform call's text is inside the JSON still arriving: sent whole at the end.
      if (call.item.type === 'function_call') out.push(event('response.function_call_arguments.delta', { item_id: call.item.id, output_index: call.index, delta: more }));
    }
    return out;
  };
  const closeCalls = () => [...calls.values()].flatMap(({ item, index, args }) => {
    const at = { item_id: item.id, output_index: index };
    item.status = 'completed';
    if (item.type === 'custom_tool_call') {
      item.input = customInput(args);
      return [
        event('response.custom_tool_call_input.delta', { ...at, delta: item.input }),
        event('response.custom_tool_call_input.done', { ...at, input: item.input }),
        event('response.output_item.done', { output_index: index, item }),
      ];
    }
    item.arguments = args || '{}';
    return [
      event('response.function_call_arguments.done', { ...at, arguments: item.arguments }),
      event('response.output_item.done', { output_index: index, item }),
    ];
  });

  return {
    /** One chat chunk (or a whole completion, its message read as a delta). */
    take(d) {
      if (!d || typeof d !== 'object') return [];
      if (typeof d.model === 'string' && d.model) model = d.model;
      if (d.usage) usage = d.usage;
      const out = start();
      for (const c of list(d.choices)) {
        const delta = c?.delta || c?.message;
        if (typeof delta?.content === 'string' && delta.content) out.push(...addText(delta.content));
        for (const [i, tc] of list(delta?.tool_calls).entries()) out.push(...addCall(tc, i));
        if (c?.finish_reason) finish = c.finish_reason;
      }
      return out;
    },
    /** The closing events, and the finished response in the last of them. */
    end() {
      const out = start();
      // Cut off: no finish_reason came. A half-written tool call must not look finished.
      if (!finish) {
        out.push(event('response.failed', { response: response('failed', { error: { code: 'server_error', message: 'the model server ended its answer early' } }) }));
        return out;
      }
      out.push(...closeMessage(), ...closeCalls());
      const reason = finish === 'length' ? 'max_output_tokens' : finish === 'content_filter' ? 'content_filter' : '';
      out.push(reason
        ? event('response.incomplete', { response: response('incomplete', { incomplete_details: { reason } }) })
        : event('response.completed', { response: response('completed') }));
      return out;
    },
  };
}

const frames = (events) => events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join('');

/**
 * A chat/completions SSE stream as a Responses one: push() each chunk as it
 * arrives and send what it returns, then what end() returns.
 * @param {any} request the Responses request being answered
 */
export function createResponsesStream(request) {
  const answer = createAnswer(request);
  const decoder = new TextDecoder();
  let buf = '';
  const lines = (text) => {
    buf += text;
    const events = [];
    let nl;
    while ((nl = buf.indexOf('\n')) !== -1) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (!data || data === '[DONE]') continue;
      try { events.push(...answer.take(JSON.parse(data))); } catch { /* not a JSON line */ }
    }
    return frames(events);
  };
  return {
    push: (chunk) => lines(decoder.decode(chunk, { stream: true })),
    end: () => lines(`${decoder.decode()}\n`) + frames(answer.end()),
  };
}

/** A buffered chat completion as the Responses object. */
export function chatAsResponse(completion, request) {
  const answer = createAnswer(request);
  // A whole body was not cut off, whether or not the server gave a finish_reason.
  answer.take({ ...completion, choices: list(completion?.choices).map((c) => ({ ...c, finish_reason: c?.finish_reason || 'stop' })) });
  return answer.end().at(-1).response;
}
