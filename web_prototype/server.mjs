import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const PUBLIC_DIR = path.join(import.meta.dirname, 'public');
const KB_PATH = path.join(ROOT, 'knowledge_base', 'faqs.json');
const MEMORY_FILE = path.join(ROOT, 'data', 'node_memory_sessions.json');
const SUMMARY_FILE = path.join(ROOT, 'reports', 'eda_summary.json');
const FIG_DIR = path.join(ROOT, 'reports', 'figures');

const AI_DISCLOSURE =
  'I am an AI-powered customer support assistant. You can request a human support specialist at any time.';

const faqs = JSON.parse(fs.readFileSync(KB_PATH, 'utf8'));

// Build TF-IDF index over FAQ knowledge base
function tokenize(text) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) || []);
}

const df = new Map();
const docTokens = faqs.map((d) => {
  const tokens = tokenize(`${d.title} ${d.intent} ${d.category} ${d.content}`);
  for (const t of new Set(tokens)) {
    df.set(t, (df.get(t) || 0) + 1);
  }
  return tokens;
});

const idf = new Map();
for (const [tok, freq] of df.entries()) {
  idf.set(tok, Math.log((faqs.length + 1) / (freq + 1)) + 1);
}

const docVectors = docTokens.map((tokens) => {
  const tf = new Map();
  for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
  const vec = new Map();
  let sq = 0;
  for (const [t, c] of tf.entries()) {
    const w = (c / Math.max(tokens.length, 1)) * (idf.get(t) || 1);
    vec.set(t, w);
    sq += w * w;
  }
  const norm = Math.sqrt(sq) || 1;
  for (const [t, w] of vec.entries()) vec.set(t, w / norm);
  return vec;
});

export function retrieveKB(query, intentHint = null, topK = 2) {
  const tokens = tokenize(`${query} ${intentHint || ''}`);
  const tf = new Map();
  for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
  const qVec = new Map();
  let sq = 0;
  for (const [t, c] of tf.entries()) {
    const w = (c / Math.max(tokens.length, 1)) * (idf.get(t) || 1);
    qVec.set(t, w);
    sq += w * w;
  }
  const norm = Math.sqrt(sq) || 1;
  for (const [t, w] of qVec.entries()) qVec.set(t, w / norm);

  return faqs
    .map((doc, idx) => {
      const dVec = docVectors[idx];
      let sim = 0;
      for (const [t, w] of qVec.entries()) {
        sim += w * (dVec.get(t) || 0);
      }
      if (intentHint && doc.intent === intentHint) sim += 0.15;
      return { ...doc, score: Number(Math.min(1, sim).toFixed(4)) };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

const INTENT_KEYWORDS = {
  returns: ['return', 'refund', 'exchange', 'damaged', 'defective', 'send back', 'pickup', 'money back'],
  shipping: ['ship', 'shipping', 'delivery', 'tracking', 'courier', 'package', 'delayed', 'dispatch', 'address'],
  billing: ['bill', 'billing', 'charge', 'invoice', 'payment', 'credit card', 'promo', 'discount', 'duplicate'],
  account: ['account', 'login', 'password', 'locked', '2fa', 'otp', 'profile', 'delete account', 'sign in'],
  technical: ['wifi', 'bluetooth', 'error', 'crash', 'firmware', 'update', 'bug', 'disconnect', 'sync', 'fan'],
  product_info: ['warranty', 'spec', 'specification', 'battery', 'compatible', 'support', 'water', 'storage', 'model'],
  complaint: ['complaint', 'angry', 'terrible', 'worst', 'disappointed', 'supervisor', 'manager', 'unacceptable', 'third time'],
};

const HARMFUL_RE = /\b(kill|suicide|self[- ]harm|bomb|explosive|hack into|steal password|phishing)\b/i;
const SENSITIVE_RE = /\b(medical diagnosis|prescribe medication|legal advice|lawsuit advice|invest my savings|financial advice)\b/i;
const HUMAN_RE = /\b(human|agent|representative|supervisor|manager|escalate|talk to someone)\b/i;

export function maskPII(text) {
  const masked = text
    .replace(/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, '[REDACTED_EMAIL]')
    .replace(/\b(?:\d[ -]*?){13,16}\b/g, '[REDACTED_CARD]')
    .replace(/\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}\b/g, '[REDACTED_PHONE]');
  return { masked, redacted: masked !== text };
}

function loadSessions() {
  if (fs.existsSync(MEMORY_FILE)) {
    try {
      return JSON.parse(fs.readFileSync(MEMORY_FILE, 'utf8'));
    } catch {
      return {};
    }
  }
  return {};
}

function saveSessions(sessions) {
  fs.writeFileSync(MEMORY_FILE, JSON.stringify(sessions, null, 2), 'utf8');
}

const PRODUCT_KEYWORDS = {
  phone: 'Smartphones & Tablets',
  tablet: 'Smartphones & Tablets',
  laptop: 'Laptops & Workstations',
  headphone: 'Audio & Headphones',
  bluetooth: 'Audio & Headphones',
  router: 'Networking & Routers',
  wifi: 'Networking & Routers',
  watch: 'Wearables & Fitness',
  console: 'Gaming Consoles',
  subscription: 'Cloud & SaaS Subscriptions',
};

export function handleChat(sessionId, rawMessage, sessionsMap = loadSessions()) {
  const t0 = performance.now();
  const mem = sessionsMap[sessionId] || {
    session_id: sessionId,
    turns: [],
    summary: '',
    entities: {},
    low_confidence_streak: 0,
    escalated: false,
  };

  const turnId = mem.turns.length + 1;
  const { masked, redacted } = maskPII(rawMessage.trim());

  if (HARMFUL_RE.test(masked) || SENSITIVE_RE.test(masked)) {
    const reason = HARMFUL_RE.test(masked) ? 'guardrail:harmful_content' : 'guardrail:sensitive_personal_decision';
    const reply =
      `${AI_DISCLOSURE} ` +
      (HARMFUL_RE.test(masked)
        ? 'I cannot assist with harmful or unsafe requests. This session has been flagged and escalated.'
        : 'I am not authorized to give medical, legal, or financial personal advice. I am escalating your request to a human specialist.');
    const elapsed = Math.max(1, Math.round(performance.now() - t0));
    mem.turns.push({
      turn_id: turnId,
      user_query: masked,
      intent: 'complaint',
      confidence_score: 0.95,
      retrieved_doc_ids: ['KB-SEC-801'],
      llm_response: reply,
      escalated: 1,
      response_time_ms: elapsed,
      timestamp: new Date().toISOString(),
    });
    mem.escalated = true;
    mem.summary = `Session ${sessionId} escalated (${reason}) at turn ${turnId}.`;
    sessionsMap[sessionId] = mem;
    saveSessions(sessionsMap);
    return {
      session_id: sessionId,
      turn_id: turnId,
      intent: 'complaint',
      confidence_score: 0.95,
      escalated: 1,
      escalation_reason: reason,
      response_time_ms: elapsed,
      retrieved_doc_ids: ['KB-SEC-801'],
      retrieved_context: '[KB-SEC-801] AI Disclosure & Sensitive Personal Decision Guardrail',
      reply,
      memory_summary: mem.summary,
      entities: mem.entities,
      ai_disclosure: AI_DISCLOSURE,
      pii_redacted: redacted,
    };
  }

  // Intent classification with conversation memory carry-over
  const lowered = masked.toLowerCase();
  let bestIntent = null;
  let bestScore = 0;
  for (const [intent, kws] of Object.entries(INTENT_KEYWORDS)) {
    const hits = kws.filter((k) => lowered.includes(k)).length;
    if (hits > 0) {
      const score = Math.min(0.99, 0.68 + hits * 0.09);
      if (score > bestScore) {
        bestScore = score;
        bestIntent = intent;
      }
    }
  }
  if (!bestIntent) {
    if (mem.entities.last_intent && lowered.split(/\s+/).length <= 6) {
      bestIntent = mem.entities.last_intent;
      bestScore = 0.64;
    } else {
      bestIntent = 'product_info';
      bestScore = 0.58;
    }
  }
  const confidence = Number(bestScore.toFixed(3));
  mem.low_confidence_streak = confidence < 0.65 ? mem.low_confidence_streak + 1 : 0;

  // Entity extraction
  const ordMatch = masked.match(/\b(?:ORD|ORDER|#)[-\s]?(\d{4,10})\b/i);
  if (ordMatch) mem.entities.order_id = `ORD-${ordMatch[1]}`;
  for (const [kw, cat] of Object.entries(PRODUCT_KEYWORDS)) {
    if (lowered.includes(kw)) {
      mem.entities.product_category = cat;
      break;
    }
  }
  mem.entities.last_intent = bestIntent;

  // Escalation logic
  let escalated = 0;
  let escalationReason = 'resolved_by_ai';
  if (HUMAN_RE.test(masked)) {
    escalated = 1;
    escalationReason = 'explicit_human_request';
  } else if (confidence < 0.65) {
    escalated = 1;
    escalationReason = 'low_confidence<0.65';
  } else if (bestIntent === 'complaint' && turnId >= 4) {
    escalated = 1;
    escalationReason = 'multi_turn_complaint';
  } else if (mem.low_confidence_streak >= 2) {
    escalated = 1;
    escalationReason = 'repeated_low_confidence';
  }

  const retrieved = retrieveKB(masked, bestIntent, 2);
  const lead = retrieved[0];
  const entityText = Object.entries(mem.entities)
    .map(([k, v]) => `${k}=${v}`)
    .join(', ');
  const summaryPreview = `Session ${sessionId} (${turnId} turn(s)); entities: ${entityText || 'none'}`;

  let replyBody;
  if (escalated) {
    replyBody = `[AI Assistant] I understand this requires priority attention (${escalationReason}). I have packaged your conversation context (${summaryPreview}) and escalated your request to a human specialist. Reference: ${lead ? lead.doc_id : 'KB-CMP-701'}.`;
  } else {
    replyBody = `[AI Assistant] Based on ${lead.doc_id} (${lead.title}): ${lead.content}`;
  }
  const reply = turnId === 1 ? `${AI_DISCLOSURE}\n\n${replyBody}` : replyBody;

  const elapsed = Math.max(1, Math.round(performance.now() - t0));
  const docIds = retrieved.map((d) => d.doc_id);
  mem.turns.push({
    turn_id: turnId,
    user_query: masked,
    intent: bestIntent,
    confidence_score: confidence,
    retrieved_doc_ids: docIds,
    llm_response: reply,
    escalated,
    response_time_ms: elapsed,
    timestamp: new Date().toISOString(),
  });
  if (escalated) mem.escalated = true;
  const recentIntents = mem.turns.slice(-10).map((t) => t.intent).join(' -> ');
  mem.summary = `Session ${sessionId} has ${mem.turns.length} turn(s). Recent intents: ${recentIntents}. Tracked context: ${entityText || 'none'}.`;
  sessionsMap[sessionId] = mem;
  saveSessions(sessionsMap);

  return {
    session_id: sessionId,
    turn_id: turnId,
    intent: bestIntent,
    confidence_score: confidence,
    escalated,
    escalation_reason: escalationReason,
    response_time_ms: elapsed,
    retrieved_doc_ids: docIds,
    retrieved_context: retrieved.map((d) => `[${d.doc_id}] ${d.title}`).join(' | '),
    reply,
    memory_summary: mem.summary,
    entities: mem.entities,
    ai_disclosure: AI_DISCLOSURE,
    pii_redacted: redacted,
  };
}

export async function requestHandler(req, res) {
  const url = new URL(req.url || '/', 'http://localhost');

  if (req.method === 'GET' && url.pathname === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    return res.end(JSON.stringify({ status: 'ok', runtime: 'node', kb_docs: faqs.length }));
  }

  if (req.method === 'GET' && url.pathname === '/analytics') {
    const data = fs.existsSync(SUMMARY_FILE) ? fs.readFileSync(SUMMARY_FILE, 'utf8') : '{}';
    res.writeHead(200, { 'Content-Type': 'application/json' });
    return res.end(data);
  }

  if (req.method === 'GET' && url.pathname.startsWith('/figures/')) {
    const fname = path.basename(url.pathname);
    const fpath = path.join(FIG_DIR, fname);
    if (fs.existsSync(fpath) && fname.endsWith('.svg')) {
      res.writeHead(200, { 'Content-Type': 'image/svg+xml' });
      return res.end(fs.readFileSync(fpath));
    }
    res.writeHead(404);
    return res.end('Not found');
  }

  if (req.method === 'GET' && url.pathname.startsWith('/session/')) {
    const sid = decodeURIComponent(url.pathname.slice('/session/'.length));
    const sessions = loadSessions();
    const mem = sessions[sid] || { session_id: sid, turns: [], summary: '', entities: {}, escalated: false };
    res.writeHead(200, { 'Content-Type': 'application/json' });
    return res.end(JSON.stringify(mem));
  }

  if (req.method === 'DELETE' && url.pathname.startsWith('/session/')) {
    const sid = decodeURIComponent(url.pathname.slice('/session/'.length));
    const sessions = loadSessions();
    delete sessions[sid];
    saveSessions(sessions);
    res.writeHead(200, { 'Content-Type': 'application/json' });
    return res.end(JSON.stringify({ status: 'cleared', session_id: sid }));
  }

  if (req.method === 'POST' && url.pathname === '/chat') {
    let body = '';
    for await (const chunk of req) body += chunk;
    try {
      const { session_id, message } = JSON.parse(body || '{}');
      if (!session_id || !message) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ error: 'session_id and message are required' }));
      }
      const out = handleChat(String(session_id), String(message));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify(out));
    } catch (err) {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      return res.end(JSON.stringify({ error: String(err) }));
    }
  }

  // Serve index.html
  if (req.method === 'GET' && (url.pathname === '/' || url.pathname === '/index.html')) {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    return res.end(fs.readFileSync(path.join(PUBLIC_DIR, 'index.html'), 'utf8'));
  }

  res.writeHead(404);
  res.end('Not Found');
}

export function createServer() {
  return http.createServer(requestHandler);
}

if (import.meta.url === `file:///${process.argv[1].replace(/\\/g, '/')}`) {
  const port = Number(process.env.PORT || 8765);
  const server = createServer();
  server.listen(port, '127.0.0.1', () => {
    console.log(`Support Chatbot Prototype running at http://127.0.0.1:${port}`);
  });
}
