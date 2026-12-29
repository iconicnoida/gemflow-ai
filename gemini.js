/* ==========================================================================
   GemFlow AI — Gemini Engine, Prompt Builder & Deterministic Tally Calculator
   ========================================================================== */

// Primary active models (December 2026); falls back to dynamic ListModels discovery on 404/deprecation.
const GEMINI_MODELS = [
  'gemini-3.5-flash-lite',
  'gemini-3.8-flash',
  'gemini-3.6-flash',
  'gemini-3.1-flash-lite',
  'gemini-2.5-flash-lite'
];
const GEMINI_ENDPOINT_BASE = 'https://generativelanguage.googleapis.com/v1beta/models';
const discoveredModelsByKey = new Map();

export const MOOD_INSTRUCTIONS = {
  clean: 'Clear, natural, polished, well-punctuated, zero fluff.',
  humble: 'Modest, respectful, polite, gracious, never boastful.',
  executive: 'Decisive, concise, high-impact, boardroom-ready leadership tone.',
  casual: 'Warm, relaxed, conversational, natural everyday phrasing.',
  firm: 'Direct, assertive, clear boundaries, confident without being rude.',
  empathetic: 'Understanding, caring, validating, gentle and supportive.',
  persuasive: 'Compelling, benefit-focused, motivating, clear call to action.',
  luxury: 'Refined, boutique, elevated, poised, high-end hospitality/salon elegance.',
  'ultra-short': 'Terse and crisp. Minimum words needed while keeping every fact verbatim.',
  apologetic: 'Sincere, accountable, courteous, focused on resolution.'
};

export const MODE_INSTRUCTIONS = {
  chat: 'Format as a ready-to-send chat message (WhatsApp/SMS style). Short readable paragraphs, no subject line, no email sign-off unless spoken.',
  tally: [
    'Extract every item and its numeric amount into compact lines strictly formatted as:',
    'Item = Amount',
    'Rules for Tally output:',
    '- One item per line.',
    '- Do NOT use bullets, numbering, or markdown bold.',
    '- Preserve the exact currency symbol if spoken/written (e.g. ₹, $, €, £), or plain numbers otherwise.',
    '- Keep item names concise and verbatim.',
    '- End with a single summary line formatted exactly as: Total = Amount',
    '- If multiple units of an item are mentioned (e.g. "2 haircuts 500 each"), compute the line amount accurately (e.g. Haircut (2 × 500) = 1000).'
  ].join('\n'),
  prompt: 'Transform the input into a crisp, high-leverage AI prompt. Structure clearly with concise Role, Goal/Task, Key Facts & Constraints, and Desired Output Format. Preserve all original specifics verbatim.',
  social: 'Format as an engaging social media post/caption with crisp rhythm, clean line breaks, and up to 3 relevant subtle hashtags at the end only if helpful.',
  email: 'Format as a polished email starting with "Subject: <concise subject>", followed by a greeting, clean concise body, and courteous sign-off.',
  salon: 'Salon Dictation Mode: Format cleanly for a luxury beauty, hair, or spa salon workflow (client visit notes, hair color/treatment formulas & ratios, booking confirmations, aftercare tips, or service summaries). Preserve every product name, shade code, mixing ratio, timing, stylist name, date, and price verbatim.'
};

/**
 * Parse a numeric token like "₹1,250.50", "-200", "$45", "1200/=" into { symbol, value, decimals }.
 */
export function parseAmountToken(raw) {
  if (typeof raw !== 'string') return null;
  const cleaned = raw.trim().replace(/\/-$/, '').replace(/\/=$/, '');
  const symbolMatch = cleaned.match(/^[₹$€£¥]|^(Rs\.?|INR|USD|EUR|GBP)\s*/i);
  const symbol = symbolMatch ? symbolMatch[0].trim() : '';
  const numericStr = cleaned
    .replace(/^[₹$€£¥]|^(Rs\.?|INR|USD|EUR|GBP)\s*/i, '')
    .replace(/,/g, '')
    .replace(/\s+/g, '');

  // Support simple inline arithmetic like 2*500 or 500+200
  if (!/^-?\d+(\.\d+)?(\s*([+\-*/x×])\s*-?\d+(\.\d+)?)*$/i.test(numericStr)) {
    return null;
  }

  let value = NaN;
  if (/^-?\d+(\.\d+)?$/.test(numericStr)) {
    value = Number(numericStr);
  } else {
    value = safeEvalSimpleMath(numericStr);
  }

  if (!Number.isFinite(value)) return null;
  const decimals = numericStr.includes('.') ? Math.min(2, (numericStr.split('.')[1] || '').length) : 0;
  return { symbol, value, decimals };
}

function safeEvalSimpleMath(expr) {
  // Very small safe shunting-style evaluator for + - * / only
  const normalized = expr.replace(/[x×]/gi, '*').replace(/\s+/g, '');
  const tokens = normalized.match(/-?\d+(\.\d+)?|[+\-*/]/g);
  if (!tokens) return NaN;

  // Handle binary minus splitting when token matched as negative number after a number
  const parts = [];
  for (const tok of tokens) {
    if (parts.length > 0 && /^-\d/.test(tok) && !['+', '-', '*', '/'].includes(parts[parts.length - 1])) {
      parts.push('-');
      parts.push(tok.slice(1));
    } else {
      parts.push(tok);
    }
  }

  let i = 0;
  function parseExpr() {
    let left = parseTerm();
    while (i < parts.length && (parts[i] === '+' || parts[i] === '-')) {
      const op = parts[i++];
      const right = parseTerm();
      left = op === '+' ? left + right : left - right;
    }
    return left;
  }
  function parseTerm() {
    let left = parseFactor();
    while (i < parts.length && (parts[i] === '*' || parts[i] === '/')) {
      const op = parts[i++];
      const right = parseFactor();
      if (op === '*') left *= right;
      else left = right === 0 ? NaN : left / right;
    }
    return left;
  }
  function parseFactor() {
    const val = Number(parts[i++]);
    return Number.isFinite(val) ? val : NaN;
  }
  return parseExpr();
}

export function formatTallyAmount(amount, symbol = '', forceDecimals = 0) {
  const isNegative = amount < 0;
  const abs = Math.abs(amount);
  const hasFraction = Math.abs(abs - Math.round(abs)) > 1e-6;
  const decimals = hasFraction ? Math.max(2, forceDecimals) : 0;

  const locale = symbol === '₹' || /^Rs/i.test(symbol) || /^INR/i.test(symbol) ? 'en-IN' : 'en-US';
  const formatted = abs.toLocaleString(locale, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals
  });

  const prefix = symbol ? (/^(Rs\.?|INR|USD|EUR|GBP)$/i.test(symbol) ? `${symbol} ` : symbol) : '';
  return `${isNegative ? '-' : ''}${prefix}${formatted}`;
}

/**
 * Parse lines of text into Tally items and summary state.
 */
export function parseTallyLines(text) {
  const lines = (text || '').split(/\r?\n/);
  const items = [];
  let recordedTotal = null;
  let currencySymbol = '';
  let maxDecimals = 0;
  let otherLines = [];

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;

    // Match "Label = Amount" (also ignore bullet prefixes if pasted)
    const match = trimmed.replace(/^[-•*]\s*/, '').match(/^(.+?)\s*=\s*(.+)$/);
    if (!match) {
      otherLines.push(trimmed);
      continue;
    }

    const label = match[1].trim();
    const amountRaw = match[2].trim();
    const parsed = parseAmountToken(amountRaw);
    if (!parsed) {
      otherLines.push(trimmed);
      continue;
    }

    if (/^(total|grand\s*total|sum|subtotal)$/i.test(label)) {
      recordedTotal = parsed.value;
      if (!currencySymbol && parsed.symbol) currencySymbol = parsed.symbol;
      continue;
    }

    if (!currencySymbol && parsed.symbol) currencySymbol = parsed.symbol;
    if (parsed.decimals > maxDecimals) maxDecimals = parsed.decimals;

    items.push({
      label,
      rawAmount: amountRaw,
      value: parsed.value,
      symbol: parsed.symbol || ''
    });
  }

  const total = items.reduce((acc, item) => acc + item.value, 0);
  const roundedTotal = Math.round(total * 100) / 100;
  const hasItems = items.length > 0;
  const isDirty = hasItems && (recordedTotal === null || Math.abs(recordedTotal - roundedTotal) > 0.005);

  return {
    items,
    otherLines,
    currencySymbol,
    maxDecimals,
    total: roundedTotal,
    recordedTotal,
    hasItems,
    isDirty,
    formattedTotal: formatTallyAmount(roundedTotal, currencySymbol, maxDecimals)
  };
}

/**
 * Rebuild compact editable "Item = Amount" lines with recalculated "Total = Amount".
 */
export function recalculateTallyText(text) {
  const parsed = parseTallyLines(text);
  if (!parsed.hasItems) return null;

  const lines = parsed.items.map((item) => {
    const sym = item.symbol || parsed.currencySymbol;
    return `${item.label} = ${formatTallyAmount(item.value, sym, parsed.maxDecimals)}`;
  });

  if (parsed.otherLines.length > 0) {
    lines.push(...parsed.otherLines);
  }

  lines.push(`Total = ${parsed.formattedTotal}`);

  return {
    text: lines.join('\n'),
    parsed
  };
}

/**
 * Apply saved Dictionary replacements locally before sending or displaying.
 */
export function applyDictionaryReplacements(text, dictionary = []) {
  let out = text;
  for (const entry of dictionary) {
    if (entry.term && entry.replacement && entry.term.trim() && entry.replacement.trim()) {
      const escaped = entry.term.trim().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const regex = new RegExp(`\\b${escaped}\\b`, 'gi');
      out = out.replace(regex, entry.replacement.trim());
    }
  }
  return out;
}

/**
 * Build ordered list of saved API keys starting from activeKeyId for circular fallback.
 */
export function getOrderedApiKeys(apiKeys = [], activeKeyId = null) {
  const valid = apiKeys.filter((k) => k && k.key && k.key.trim());
  if (valid.length === 0) return [];
  const startIndex = Math.max(0, valid.findIndex((k) => k.id === activeKeyId));
  return [...valid.slice(startIndex), ...valid.slice(0, startIndex)];
}

/**
 * Construct system prompt tailored to action, mode, mood, language, dictionary & snippets.
 */
function buildSystemInstruction({ action, mode, mood, language, dictionary, snippets }) {
  const coreRules = [
    'You are GemFlow AI, a precision voice dictation editor and tone-rewriting assistant.',
    'STRICT FIDELITY RULES:',
    '1. Remove spoken filler words and disfluencies (um, uh, er, like, you know, basically, actually, literally, I mean, okay so, etc.).',
    '2. Resolve self-corrections cleanly so only the speaker’s final intended wording remains (e.g. "meet Tuesday no wait Wednesday at 4pm" -> "meet Wednesday at 4pm").',
    '3. Preserve ALL original facts, proper names, dates, times, phone numbers, addresses, ratios, and numbers VERBATIM. Never invent, alter, round, or drop factual details.',
    '4. Return ONLY the final rewritten text with no preamble, no quotes, and no meta-commentary.'
  ];

  const dictTerms = (dictionary || []).filter((d) => d.term && d.term.trim());
  if (dictTerms.length > 0) {
    const formattedDict = dictTerms
      .map((d) => (d.replacement && d.replacement.trim() ? `"${d.term}" -> "${d.replacement}"` : `"${d.term}"`))
      .join(', ');
    coreRules.push(`CUSTOM DICTIONARY (use exact spellings): ${formattedDict}`);
  }

  const validSnippets = (snippets || []).filter((s) => s.trigger && s.content);
  if (validSnippets.length > 0) {
    const formattedSnippets = validSnippets
      .map((s) => `trigger "${s.trigger}" => "${s.content.replace(/\s+/g, ' ').trim()}"`)
      .join(' | ');
    coreRules.push(`SNIPPETS (if the user mentions a snippet trigger clearly intending to insert it, expand it verbatim): ${formattedSnippets}`);
  }

  coreRules.push(`OUTPUT LANGUAGE: Write the output in ${language || 'English'}. (Keep exact names, brands, numbers, and currency symbols unchanged.)`);

  if (action === 'prompt') {
    coreRules.push(`TASK: ${MODE_INSTRUCTIONS.prompt}`);
    coreRules.push(`TONE: ${MOOD_INSTRUCTIONS[mood] || MOOD_INSTRUCTIONS.clean}`);
  } else if (action === 'solve') {
    coreRules.push('TASK: Directly solve, answer, calculate, or resolve the user’s request/question/math/scheduling puzzle clearly and concisely. Show clean structured answer with exact numbers verified. Keep all user facts verbatim.');
  } else {
    coreRules.push(`MODE: ${MODE_INSTRUCTIONS[mode] || MODE_INSTRUCTIONS.chat}`);
    coreRules.push(`MOOD TONE (${mood}): ${MOOD_INSTRUCTIONS[mood] || MOOD_INSTRUCTIONS.clean}`);
  }

  return coreRules.join('\n');
}

/**
 * Dynamically query available generateContent-capable text models for a key
 * so the app self-heals if Google deprecates older model IDs.
 */
async function discoverGeminiModels(keyValue) {
  if (discoveredModelsByKey.has(keyValue)) {
    return discoveredModelsByKey.get(keyValue);
  }
  try {
    const controller = new AbortController();
    const tid = setTimeout(() => controller.abort(), 10000);
    const res = await fetch(`${GEMINI_ENDPOINT_BASE}?key=${encodeURIComponent(keyValue)}&pageSize=100`, {
      signal: controller.signal
    });
    clearTimeout(tid);
    if (!res.ok) return [];

    const data = await res.json();
    const candidates = (data?.models || [])
      .filter((m) => Array.isArray(m.supportedGenerationMethods) && m.supportedGenerationMethods.includes('generateContent'))
      .map((m) => String(m.name || '').replace(/^models\//, ''))
      .filter((name) =>
        /^gemini-/i.test(name) &&
        !/(tts|image|live|embed|audio|whisper|aqa|vision|computer-use|robotics|deep-research|veo|imagen|translat)/i.test(name)
      );

    // Prioritize latest Flash / Flash-Lite text models for fast voice dictation rewriting
    const scoreModel = (name) => {
      const verMatch = name.match(/^gemini-(\d+(?:\.\d+)?)/i);
      const ver = verMatch ? parseFloat(verMatch[1]) : 0;
      const isFlash = /flash/i.test(name) ? 100 : 0;
      const isLite = /flash-lite/i.test(name) ? 10 : 0;
      const isPreview = /preview|exp/i.test(name) ? -25 : 0;
      return isFlash + isLite + isPreview + ver * 2;
    };

    const sorted = [...new Set(candidates)].sort((a, b) => scoreModel(b) - scoreModel(a)).slice(0, 5);
    discoveredModelsByKey.set(keyValue, sorted);
    return sorted;
  } catch {
    return [];
  }
}

/**
 * Shared executor with active-key priority, automatic multi-key fallback,
 * Gemini 3.x thought stripping, and dynamic ListModels auto-discovery.
 */
async function executeGeminiRequest({ body, apiKeys = [], activeKeyId = null, timeoutMs = 30000 }) {
  const orderedKeys = getOrderedApiKeys(apiKeys, activeKeyId);
  if (orderedKeys.length === 0) {
    const err = new Error('NO_API_KEYS');
    err.code = 'NO_API_KEYS';
    throw err;
  }

  const errors = [];
  const primaryKeyName = orderedKeys[0].name;

  for (let i = 0; i < orderedKeys.length; i++) {
    const entry = orderedKeys[i];
    const keyValue = entry.key.trim();

    const cached = discoveredModelsByKey.get(keyValue) || [];
    const modelQueue = [...new Set([...cached, ...GEMINI_MODELS])];
    let triedDiscovery = cached.length > 0;

    for (let mIdx = 0; mIdx < modelQueue.length; mIdx++) {
      const model = modelQueue[mIdx];
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

      try {
        const res = await fetch(`${GEMINI_ENDPOINT_BASE}/${model}:generateContent?key=${encodeURIComponent(keyValue)}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: controller.signal,
          body: JSON.stringify(body)
        });

        clearTimeout(timeoutId);

        if (res.ok) {
          const data = await res.json();
          const output = data?.candidates?.[0]?.content?.parts
            ?.filter((p) => !p.thought && typeof p.text === 'string')
            .map((p) => p.text)
            .join('')
            .trim();

          if (!output) {
            throw new Error('Empty response returned by Gemini.');
          }

          return {
            text: output,
            usedKeyId: entry.id,
            usedKeyName: entry.name,
            fellBack: i > 0,
            fallbackFrom: i > 0 ? primaryKeyName : null,
            model
          };
        }

        let apiMsg = `HTTP ${res.status}`;
        try {
          const errJson = await res.json();
          if (errJson?.error?.message) apiMsg = errJson.error.message;
        } catch {
          // ignore JSON parse errors
        }

        const isModelUnavailable =
          res.status === 404 ||
          /no longer available|not found|deprecated|not supported for generateContent|model .* unavailable/i.test(apiMsg);

        if (isModelUnavailable) {
          errors.push(`${entry.name} (${model}): ${apiMsg}`);
          if (mIdx === modelQueue.length - 1 && !triedDiscovery) {
            triedDiscovery = true;
            const liveModels = await discoverGeminiModels(keyValue);
            for (const lm of liveModels) {
              if (!modelQueue.includes(lm)) modelQueue.push(lm);
            }
          }
          continue;
        }

        if ([400, 401, 403, 429].includes(res.status)) {
          errors.push(`${entry.name}: ${apiMsg}`);
          break;
        }

        errors.push(`${entry.name}: ${apiMsg}`);
        break;
      } catch (fetchErr) {
        clearTimeout(timeoutId);
        const msg = fetchErr.name === 'AbortError' ? 'Request timed out' : (fetchErr.message || 'Network error');
        errors.push(`${entry.name}: ${msg}`);
        break;
      }
    }
  }

  const finalErr = new Error(errors[errors.length - 1] || 'All Gemini API keys failed.');
  finalErr.code = 'ALL_KEYS_FAILED';
  finalErr.details = errors;
  throw finalErr;
}

/**
 * Call Gemini REST API to rewrite/prompt/solve dictated text.
 */
export async function runGeminiTransform({
  text,
  action = 'apply',
  mode = 'chat',
  mood = 'clean',
  language = 'English',
  apiKeys = [],
  activeKeyId = null,
  dictionary = [],
  snippets = []
}) {
  const preparedText = applyDictionaryReplacements(text, dictionary);
  const systemInstruction = buildSystemInstruction({
    action,
    mode,
    mood,
    language,
    dictionary,
    snippets
  });

  return executeGeminiRequest({
    body: {
      systemInstruction: { parts: [{ text: systemInstruction }] },
      contents: [{ role: 'user', parts: [{ text: preparedText }] }]
    },
    apiKeys,
    activeKeyId,
    timeoutMs: 30000
  });
}

function normalizeAudioMime(rawMime) {
  const base = String(rawMime || '').split(';')[0].trim().toLowerCase();
  if (!base) return 'audio/mp4';
  if (base === 'audio/x-m4a' || base === 'audio/m4a' || base === 'audio/mp4a-latm') return 'audio/mp4';
  if (base === 'audio/x-wav' || base === 'audio/wave') return 'audio/wav';
  if (base === 'audio/x-aac') return 'audio/aac';
  if (base === 'audio/mp3') return 'audio/mpeg';
  return base;
}

/**
 * Transcribe recorded audio verbatim using Gemini multimodal input.
 * Used seamlessly in iOS standalone PWAs and browsers where Web Speech API is blocked.
 */
export async function transcribeAudioWithGemini({
  base64Data,
  mimeType = 'audio/mp4',
  language = 'English',
  apiKeys = [],
  activeKeyId = null,
  dictionary = []
}) {
  const cleanMime = normalizeAudioMime(mimeType);
  const dictTerms = (dictionary || []).filter((d) => d.term && d.term.trim());
  const dictHint = dictTerms.length > 0
    ? ` Pay attention to these exact spellings/names: ${dictTerms.map((d) => d.replacement || d.term).join(', ')}.`
    : '';

  const prompt = [
    'Transcribe this voice recording verbatim.',
    'Keep the speaker’s exact words, names, numbers, dates, prices, filler words, and self-corrections (do NOT rewrite or summarize — return raw transcription only).',
    `Primary language hint: ${language || 'English'} (if the speaker switches or mixes languages such as Hinglish, transcribe accurately as spoken in Roman script or the spoken language).`,
    'If the recording is silent or contains no discernible speech, respond with exactly: [SILENCE]',
    'Return ONLY the transcript text with no quotes or explanation.'
  ].join(' ') + dictHint;

  return executeGeminiRequest({
    body: {
      contents: [{
        role: 'user',
        parts: [
          { text: prompt },
          { inlineData: { mimeType: cleanMime, data: base64Data } }
        ]
      }]
    },
    apiKeys,
    activeKeyId,
    timeoutMs: 45000
  });
}

/**
 * Lightweight live health check for the active Gemini API key.
 */
export async function testGeminiApiKey({ apiKeys = [], activeKeyId = null }) {
  return executeGeminiRequest({
    body: {
      contents: [{ role: 'user', parts: [{ text: 'Reply with exactly: OK' }] }]
    },
    apiKeys,
    activeKeyId,
    timeoutMs: 15000
  });
}
