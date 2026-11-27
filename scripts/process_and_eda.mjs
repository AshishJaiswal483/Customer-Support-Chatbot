import fs from 'node:fs';
import path from 'node:path';

const ROOT = path.resolve(import.meta.dirname, '..');
const DATA_DIR = path.join(ROOT, 'data');
const FIG_DIR = path.join(ROOT, 'reports', 'figures');
fs.mkdirSync(FIG_DIR, { recursive: true });

// 1. Parse raw dataset.csv
const rawText = fs.readFileSync(path.join(DATA_DIR, 'dataset.csv'), 'utf8').trim();
const lines = rawText.split(/\r?\n/);
const header = lines[0].split(',');
const rows = lines.slice(1).map((line, idx) => {
  const [session_id, turn_id, intent, confidence_score, escalated, satisfaction_score, response_time_ms] = line.split(',');
  return {
    row_num: idx + 1,
    session_id: session_id.trim(),
    turn_id: Number(turn_id),
    intent: intent.trim(),
    confidence_score: Number(confidence_score),
    escalated: Number(escalated),
    satisfaction_score: Number(satisfaction_score),
    response_time_ms: Number(response_time_ms),
  };
});

console.log(`Loaded ${rows.length} rows with columns: ${header.join(', ')}`);

// 2. Data Quality & Cleaning Checks
let missingCount = 0;
let invalidTypes = 0;
const seenPairs = new Set();
const duplicateSessionTurn = [];
const cleaned = [];

for (const r of rows) {
  if (
    !r.session_id ||
    !r.intent ||
    Number.isNaN(r.turn_id) ||
    Number.isNaN(r.confidence_score) ||
    Number.isNaN(r.escalated) ||
    Number.isNaN(r.satisfaction_score) ||
    Number.isNaN(r.response_time_ms)
  ) {
    missingCount++;
    continue;
  }
  if (r.confidence_score < 0 || r.confidence_score > 1 || ![0, 1].includes(r.escalated) || r.satisfaction_score < 1 || r.satisfaction_score > 5) {
    invalidTypes++;
    continue;
  }
  const key = `${r.session_id}::${r.turn_id}`;
  if (seenPairs.has(key)) {
    duplicateSessionTurn.push(key);
  } else {
    seenPairs.add(key);
  }
  cleaned.push(r);
}

// Write cleaned CSV (preserving all valid rows, sorted cleanly by session_id then turn_id for modeling, plus keeping exact cleaned 500)
const cleanedCsv = [
  header.join(','),
  ...cleaned.map(r => `${r.session_id},${r.turn_id},${r.intent},${r.confidence_score},${r.escalated},${r.satisfaction_score},${r.response_time_ms}`)
].join('\n') + '\n';
fs.writeFileSync(path.join(DATA_DIR, 'dataset_cleaned.csv'), cleanedCsv, 'utf8');

// 3. Statistical Summary Helper
function stats(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const n = s.length;
  const sum = s.reduce((a, b) => a + b, 0);
  const mean = sum / n;
  const variance = s.reduce((a, b) => a + (b - mean) ** 2, 0) / n;
  const q = (p) => {
    const idx = (n - 1) * p;
    const lo = Math.floor(idx);
    const hi = Math.ceil(idx);
    return lo === hi ? s[lo] : s[lo] + (s[hi] - s[lo]) * (idx - lo);
  };
  return {
    count: n,
    mean: Number(mean.toFixed(4)),
    std: Number(Math.sqrt(variance).toFixed(4)),
    min: s[0],
    p25: Number(q(0.25).toFixed(4)),
    median: Number(q(0.5).toFixed(4)),
    p75: Number(q(0.75).toFixed(4)),
    p95: Number(q(0.95).toFixed(4)),
    max: s[n - 1],
  };
}

function pearson(xs, ys) {
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < xs.length; i++) {
    const vx = xs[i] - mx;
    const vy = ys[i] - my;
    num += vx * vy;
    dx += vx * vx;
    dy += vy * vy;
  }
  return Number((num / Math.sqrt(dx * dy)).toFixed(4));
}

const intents = [...new Set(cleaned.map(r => r.intent))].sort();
const uniqueSessions = new Set(cleaned.map(r => r.session_id)).size;
const escalatedRows = cleaned.filter(r => r.escalated === 1);
const nonEscalatedRows = cleaned.filter(r => r.escalated === 0);

const byIntent = {};
for (const intent of intents) {
  const sub = cleaned.filter(r => r.intent === intent);
  const esc = sub.filter(r => r.escalated === 1).length;
  byIntent[intent] = {
    count: sub.length,
    pct: Number(((sub.length / cleaned.length) * 100).toFixed(2)),
    escalated_count: esc,
    escalation_rate_pct: Number(((esc / sub.length) * 100).toFixed(2)),
    avg_confidence: Number((sub.reduce((a, b) => a + b.confidence_score, 0) / sub.length).toFixed(4)),
    avg_satisfaction: Number((sub.reduce((a, b) => a + b.satisfaction_score, 0) / sub.length).toFixed(4)),
    avg_response_ms: Number((sub.reduce((a, b) => a + b.response_time_ms, 0) / sub.length).toFixed(1)),
  };
}

const byTurn = {};
for (let t = 1; t <= 10; t++) {
  const sub = cleaned.filter(r => r.turn_id === t);
  if (sub.length === 0) continue;
  const esc = sub.filter(r => r.escalated === 1).length;
  byTurn[t] = {
    count: sub.length,
    escalation_rate_pct: Number(((esc / sub.length) * 100).toFixed(2)),
    avg_satisfaction: Number((sub.reduce((a, b) => a + b.satisfaction_score, 0) / sub.length).toFixed(4)),
    avg_confidence: Number((sub.reduce((a, b) => a + b.confidence_score, 0) / sub.length).toFixed(4)),
  };
}

const summary = {
  total_rows: cleaned.length,
  missing_rows_removed: missingCount,
  invalid_rows_removed: invalidTypes,
  duplicate_session_turn_pairs: duplicateSessionTurn.length,
  duplicate_pairs_sample: duplicateSessionTurn.slice(0, 5),
  unique_sessions: uniqueSessions,
  escalation_count: escalatedRows.length,
  escalation_rate_pct: Number(((escalatedRows.length / cleaned.length) * 100).toFixed(2)),
  numeric_summary: {
    turn_id: stats(cleaned.map(r => r.turn_id)),
    confidence_score: stats(cleaned.map(r => r.confidence_score)),
    satisfaction_score: stats(cleaned.map(r => r.satisfaction_score)),
    response_time_ms: stats(cleaned.map(r => r.response_time_ms)),
  },
  escalated_vs_non_escalated: {
    escalated_avg_confidence: Number((escalatedRows.reduce((a, b) => a + b.confidence_score, 0) / escalatedRows.length).toFixed(4)),
    non_escalated_avg_confidence: Number((nonEscalatedRows.reduce((a, b) => a + b.confidence_score, 0) / nonEscalatedRows.length).toFixed(4)),
    escalated_avg_satisfaction: Number((escalatedRows.reduce((a, b) => a + b.satisfaction_score, 0) / escalatedRows.length).toFixed(4)),
    non_escalated_avg_satisfaction: Number((nonEscalatedRows.reduce((a, b) => a + b.satisfaction_score, 0) / nonEscalatedRows.length).toFixed(4)),
    escalated_avg_response_ms: Number((escalatedRows.reduce((a, b) => a + b.response_time_ms, 0) / escalatedRows.length).toFixed(1)),
    non_escalated_avg_response_ms: Number((nonEscalatedRows.reduce((a, b) => a + b.response_time_ms, 0) / nonEscalatedRows.length).toFixed(1)),
  },
  correlations: {
    confidence_vs_satisfaction: pearson(cleaned.map(r => r.confidence_score), cleaned.map(r => r.satisfaction_score)),
    confidence_vs_response_ms: pearson(cleaned.map(r => r.confidence_score), cleaned.map(r => r.response_time_ms)),
    turn_id_vs_satisfaction: pearson(cleaned.map(r => r.turn_id), cleaned.map(r => r.satisfaction_score)),
    response_ms_vs_satisfaction: pearson(cleaned.map(r => r.response_time_ms), cleaned.map(r => r.satisfaction_score)),
  },
  by_intent: byIntent,
  by_turn: byTurn,
};

fs.writeFileSync(path.join(ROOT, 'reports', 'eda_summary.json'), JSON.stringify(summary, null, 2), 'utf8');
console.log('EDA Summary:', JSON.stringify({
  total_rows: summary.total_rows,
  unique_sessions: summary.unique_sessions,
  duplicate_session_turn_pairs: summary.duplicate_session_turn_pairs,
  escalation_count: summary.escalation_count,
  escalation_rate_pct: summary.escalation_rate_pct,
  by_intent: Object.fromEntries(Object.entries(byIntent).map(([k, v]) => [k, { count: v.count, esc_pct: v.escalation_rate_pct, csat: v.avg_satisfaction }])),
}, null, 2));

// 4. Generate 4,500 additional synthetic rows -> 5,000 total (deterministic PRNG)
function mulberry32(seed) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(2026073);

const PRODUCT_CATEGORIES = [
  'Smartphones & Tablets',
  'Laptops & Workstations',
  'Audio & Headphones',
  'Smart Home & IoT',
  'Wearables & Fitness',
  'Gaming Consoles',
  'Cloud & SaaS Subscriptions',
  'Home Appliances',
  'Networking & Routers',
  'Accessories & Peripherals',
];

const INTENT_WEIGHTS = [
  ['technical', 0.21],
  ['billing', 0.19],
  ['product_info', 0.18],
  ['shipping', 0.16],
  ['returns', 0.14],
  ['complaint', 0.12],
  ['account', 0.10],
];
// Normalize weights
const totalW = INTENT_WEIGHTS.reduce((a, b) => a + b[1], 0);
function pickIntent() {
  let r = rand() * totalW;
  for (const [intent, w] of INTENT_WEIGHTS) {
    r -= w;
    if (r <= 0) return intent;
  }
  return 'technical';
}

const SAMPLE_QUERIES = {
  returns: [
    'I want to return my order from last week because the item arrived damaged.',
    'How do I generate a prepaid return shipping label?',
    'What is the refund timeline after returning a defective product?',
  ],
  complaint: [
    'This is the third time my issue has not been resolved. I need a supervisor!',
    'I am extremely disappointed with the delayed delivery and broken packaging.',
    'Why was I charged a restocking fee when the product was faulty?',
  ],
  product_info: [
    'Does this device support fast wireless charging and dual-SIM?',
    'What is the warranty period and battery life specification?',
    'Is this model compatible with macOS and Windows 11 out of the box?',
  ],
  account: [
    'I locked my account after too many failed password attempts.',
    'How can I update my two-factor authentication phone number?',
    'Please help me merge two duplicate customer profiles.',
  ],
  billing: [
    'I see a duplicate charge on my credit card statement for this month.',
    'My promo code discount did not apply at checkout.',
    'Can I download a GST/VAT invoice for my recent subscription renewal?',
  ],
  technical: [
    'My device keeps disconnecting from Wi-Fi after the latest firmware update.',
    'Error code E-403 appears whenever I try to sync cloud backups.',
    'The companion app crashes immediately on launch after resetting.',
  ],
  shipping: [
    'My tracking number has not updated in 4 days — where is my package?',
    'Can I change the delivery address before the courier dispatches it?',
    'Do you offer express next-day shipping to Bengaluru?',
  ],
};

const RETRIEVED_SNIPPETS = {
  returns: 'KB-RET-104: Eligible items may be returned within 30 days in original packaging; damaged-on-arrival items qualify for free pickup and 3-5 business day refund.',
  complaint: 'KB-ESC-201: Repeat unresolved complaints or negative sentiment triggers priority review and optional human agent handoff with full conversation transcript.',
  product_info: 'KB-PRD-309: Product specifications, regional compatibility, and 12-month standard manufacturer warranty terms are verified from the catalog index.',
  account: 'KB-ACC-112: Account lockouts reset automatically after 15 minutes or via verified email OTP; 2FA recovery requires identity confirmation.',
  billing: 'KB-BIL-205: Duplicate pending authorizations drop within 3-5 days; confirmed duplicate captures are refunded immediately and invoices are under Billing History.',
  technical: 'KB-TEC-418: Firmware sync errors (E-403) resolve by clearing app cache, verifying TLS/time sync, and re-pairing via Bluetooth/Wi-Fi setup.',
  shipping: 'KB-SHP-150: Standard shipping takes 3-5 business days; address updates are allowed prior to carrier handoff via Order Management.',
};

const synthetic5000 = [...cleaned.map(r => ({ ...r, is_synthetic: 0 }))];
let baseTime = Date.UTC(2026, 0, 1, 9, 0, 0); // 2026-01-01 09:00:00

function formatTs(ms) {
  const d = new Date(ms);
  const pad = (n) => String(n).padStart(2, '0');
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
}

const richRows = [];
// First enrich original 500 rows with sequential timestamps, product category, anomaly flag (~3.6%), and text fields
for (let i = 0; i < cleaned.length; i++) {
  const r = cleaned[i];
  baseTime += (12 + Math.floor(rand() * 48)) * 1000;
  const cat = PRODUCT_CATEGORIES[Math.floor(rand() * PRODUCT_CATEGORIES.length)];
  const isAnomaly = r.response_time_ms > 4750 || (r.confidence_score < 0.63 && r.escalated === 1) ? 1 : 0;
  const qList = SAMPLE_QUERIES[r.intent] || SAMPLE_QUERIES.technical;
  const query = qList[i % qList.length];
  const ctx = RETRIEVED_SNIPPETS[r.intent] || RETRIEVED_SNIPPETS.technical;
  const resp = r.escalated
    ? `[AI Assistant] I understand your concern regarding ${r.intent}. Because this requires specialized review, I am escalating your session (${r.session_id}) with full context to a human specialist.`
    : `[AI Assistant] Based on our support knowledge base: ${ctx}`;
  richRows.push({
    ...r,
    product_category: cat,
    timestamp: formatTs(baseTime),
    is_anomaly: isAnomaly,
    user_query: query,
    retrieved_context: ctx,
    llm_response: resp,
  });
}

// Generate 4,500 additional rows across 3,000 sessions (S1001..S4000)
for (let i = 0; i < 4500; i++) {
  const sessionNum = 1001 + (i % 3000);
  const session_id = `S${String(sessionNum).padStart(4, '0')}`;
  const turn_id = 1 + Math.floor(rand() * 10);
  const intent = pickIntent();
  const cat = PRODUCT_CATEGORIES[Math.floor(rand() * PRODUCT_CATEGORIES.length)];

  // ~3.5% anomalies (high latency spikes or confidence drop faults)
  const anomalyRoll = rand();
  const isAnomaly = anomalyRoll < 0.035 ? 1 : 0;

  let confidence_score = Number((0.60 + rand() * 0.398).toFixed(3));
  let response_time_ms = Math.floor(220 + rand() * 4650);
  if (isAnomaly) {
    if (rand() < 0.5) {
      confidence_score = Number((0.42 + rand() * 0.17).toFixed(3));
    } else {
      response_time_ms = Math.floor(4800 + rand() * 1700);
    }
  }

  // Realistic escalation trigger: low confidence, complaint/returns/billing, or turn >= 7
  let escProb = 0.03;
  if (confidence_score < 0.68) escProb += 0.12;
  if (intent === 'complaint') escProb += 0.10;
  if (turn_id >= 7) escProb += 0.04;
  if (isAnomaly) escProb += 0.25;
  const escalated = rand() < escProb ? 1 : 0;

  // Satisfaction correlated with confidence & absence of unresolved escalation/anomaly
  let satBase = 3.2 + (confidence_score - 0.75) * 3.0 - (escalated ? 0.8 : 0) - (isAnomaly ? 0.7 : 0) + (rand() - 0.5) * 2.4;
  const satisfaction_score = Math.max(1, Math.min(5, Math.round(satBase)));

  baseTime += (10 + Math.floor(rand() * 45)) * 1000;
  const row = {
    session_id,
    turn_id,
    intent,
    confidence_score,
    escalated,
    satisfaction_score,
    response_time_ms,
  };
  synthetic5000.push(row);

  const qList = SAMPLE_QUERIES[intent];
  const query = qList[i % qList.length];
  const ctx = RETRIEVED_SNIPPETS[intent];
  const resp = escalated
    ? `[AI Assistant] I understand your concern regarding ${intent} (${cat}). I am escalating session ${session_id} to a human agent with your prior ${turn_id - 1} turns summarized.`
    : `[AI Assistant] Regarding your ${cat} inquiry: ${ctx}`;
  richRows.push({
    ...row,
    product_category: cat,
    timestamp: formatTs(baseTime),
    is_anomaly: isAnomaly,
    user_query: query,
    retrieved_context: ctx,
    llm_response: resp,
  });
}

// Write dataset_augmented_5000.csv (exact 7 columns)
const augCsv = [
  header.join(','),
  ...synthetic5000.map(r => `${r.session_id},${r.turn_id},${r.intent},${r.confidence_score},${r.escalated},${r.satisfaction_score},${r.response_time_ms}`)
].join('\n') + '\n';
fs.writeFileSync(path.join(DATA_DIR, 'dataset_augmented_5000.csv'), augCsv, 'utf8');

// Write dataset_rich_5000.csv (with product_category, timestamp, is_anomaly, user_query, retrieved_context, llm_response)
const csvEsc = (v) => `"${String(v).replace(/"/g, '""')}"`;
const richHeader = 'session_id,turn_id,timestamp,product_category,intent,confidence_score,escalated,satisfaction_score,response_time_ms,is_anomaly,user_query,retrieved_context,llm_response';
const richCsv = [
  richHeader,
  ...richRows.map(r => [
    r.session_id, r.turn_id, r.timestamp, csvEsc(r.product_category), r.intent,
    r.confidence_score, r.escalated, r.satisfaction_score, r.response_time_ms,
    r.is_anomaly, csvEsc(r.user_query), csvEsc(r.retrieved_context), csvEsc(r.llm_response)
  ].join(','))
].join('\n') + '\n';
fs.writeFileSync(path.join(DATA_DIR, 'dataset_rich_5000.csv'), richCsv, 'utf8');

const anomalyCount = richRows.filter(r => r.is_anomaly === 1).length;
console.log(`Generated dataset_augmented_5000.csv (${synthetic5000.length} rows) & dataset_rich_5000.csv (anomalies: ${anomalyCount} = ${(anomalyCount / richRows.length * 100).toFixed(2)}%)`);

// 5. Generate 4 SVG Charts from the original 500-row EDA
const COLORS = {
  bg: '#0f172a',
  card: '#1e293b',
  grid: '#334155',
  text: '#f8fafc',
  muted: '#94a3b8',
  primary: '#38bdf8',
  secondary: '#818cf8',
  accent: '#f43f5e',
  success: '#10b981',
  warning: '#f59e0b',
};

// Chart 1: Intent Distribution & Escalation Rate by Intent
{
  const sortedIntents = Object.entries(byIntent).sort((a, b) => b[1].count - a[1].count);
  const W = 900, H = 460;
  const padL = 120, padR = 90, padT = 80, padB = 60;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxCount = Math.max(...sortedIntents.map(([, v]) => v.count));
  const rowH = plotH / sortedIntents.length;

  let bars = '';
  sortedIntents.forEach(([intent, v], i) => {
    const y = padT + i * rowH + 8;
    const h = rowH - 16;
    const w = (v.count / maxCount) * (plotW * 0.72);
    const escW = (v.escalated_count / maxCount) * (plotW * 0.72);
    bars += `
      <text x="${padL - 12}" y="${y + h / 2 + 5}" fill="${COLORS.text}" font-size="13" font-family="Segoe UI, sans-serif" text-anchor="end">${intent}</text>
      <rect x="${padL}" y="${y}" width="${w.toFixed(1)}" height="${h}" rx="4" fill="${COLORS.primary}" opacity="0.88"/>
      <rect x="${padL}" y="${y}" width="${Math.max(escW, 2).toFixed(1)}" height="${h}" rx="4" fill="${COLORS.accent}"/>
      <text x="${padL + w + 10}" y="${y + h / 2 + 5}" fill="${COLORS.text}" font-size="12" font-family="Segoe UI, sans-serif">${v.count} turns (${v.pct}%) • Esc: ${v.escalated_count} (${v.escalation_rate_pct}%)</text>
    `;
  });

  const svg1 = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
    <rect width="${W}" height="${H}" fill="${COLORS.bg}" rx="12"/>
    <text x="32" y="36" fill="${COLORS.text}" font-size="20" font-weight="700" font-family="Segoe UI, sans-serif">Intent Distribution &amp; Human Escalation Rate (n = ${cleaned.length})</text>
    <text x="32" y="58" fill="${COLORS.muted}" font-size="13" font-family="Segoe UI, sans-serif">Total Volume (Blue) vs. Escalated Turns (Coral Red) across 7 Customer Support Intents</text>
    <rect x="${W - 250}" y="22" width="12" height="12" rx="2" fill="${COLORS.primary}"/><text x="${W - 232}" y="33" fill="${COLORS.muted}" font-size="12" font-family="Segoe UI, sans-serif">Total Turns</text>
    <rect x="${W - 140}" y="22" width="12" height="12" rx="2" fill="${COLORS.accent}"/><text x="${W - 122}" y="33" fill="${COLORS.muted}" font-size="12" font-family="Segoe UI, sans-serif">Escalated</text>
    ${bars}
  </svg>`;
  fs.writeFileSync(path.join(FIG_DIR, 'intent_distribution_escalation.svg'), svg1, 'utf8');
}

// Chart 2: Satisfaction Score Distribution & Avg CSAT by Intent
{
  const W = 900, H = 460;
  const satCounts = [1, 2, 3, 4, 5].map(s => ({
    score: s,
    nonEsc: nonEscalatedRows.filter(r => r.satisfaction_score === s).length,
    esc: escalatedRows.filter(r => r.satisfaction_score === s).length,
  }));
  const maxSat = Math.max(...satCounts.map(c => c.nonEsc + c.esc));
  let leftBars = '';
  satCounts.forEach((c, i) => {
    const x = 70 + i * 70;
    const baseY = 390;
    const hNon = (c.nonEsc / maxSat) * 260;
    const hEsc = (c.esc / maxSat) * 260;
    leftBars += `
      <rect x="${x}" y="${baseY - hNon}" width="42" height="${hNon.toFixed(1)}" rx="3" fill="${COLORS.success}" opacity="0.88"/>
      <rect x="${x}" y="${baseY - hNon - hEsc}" width="42" height="${hEsc.toFixed(1)}" rx="3" fill="${COLORS.accent}"/>
      <text x="${x + 21}" y="${baseY - hNon - hEsc - 8}" fill="${COLORS.text}" font-size="12" text-anchor="middle" font-family="Segoe UI, sans-serif">${c.nonEsc + c.esc}</text>
      <text x="${x + 21}" y="${baseY + 20}" fill="${COLORS.muted}" font-size="13" text-anchor="middle" font-family="Segoe UI, sans-serif">★ ${c.score}</text>
    `;
  });

  const sortedIntents = Object.entries(byIntent).sort((a, b) => b[1].avg_satisfaction - a[1].avg_satisfaction);
  let rightBars = '';
  sortedIntents.forEach(([intent, v], i) => {
    const y = 115 + i * 40;
    const w = (v.avg_satisfaction / 5) * 260;
    rightBars += `
      <text x="530" y="${y + 18}" fill="${COLORS.text}" font-size="12" text-anchor="end" font-family="Segoe UI, sans-serif">${intent}</text>
      <rect x="542" y="${y + 2}" width="${w.toFixed(1)}" height="22" rx="4" fill="${COLORS.secondary}"/>
      <text x="${548 + w}" y="${y + 18}" fill="${COLORS.text}" font-size="12" font-family="Segoe UI, sans-serif">${v.avg_satisfaction.toFixed(2)} / 5.0</text>
    `;
  });

  const svg2 = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
    <rect width="${W}" height="${H}" fill="${COLORS.bg}" rx="12"/>
    <text x="32" y="36" fill="${COLORS.text}" font-size="20" font-weight="700" font-family="Segoe UI, sans-serif">Customer Satisfaction (CSAT) Analysis (n = ${cleaned.length})</text>
    <text x="32" y="58" fill="${COLORS.muted}" font-size="13" font-family="Segoe UI, sans-serif">Left: CSAT Score Distribution (Mean: ${summary.numeric_summary.satisfaction_score.mean}) • Right: Mean CSAT by Intent</text>
    <line x1="55" y1="390" x2="415" y2="390" stroke="${COLORS.grid}" stroke-width="1.5"/>
    ${leftBars}
    <line x1="440" y1="95" x2="440" y2="420" stroke="${COLORS.grid}" stroke-dasharray="4 4"/>
    ${rightBars}
  </svg>`;
  fs.writeFileSync(path.join(FIG_DIR, 'satisfaction_analysis.svg'), svg2, 'utf8');
}

// Chart 3: Response Time (ms) Histogram
{
  const W = 900, H = 440;
  const bins = Array.from({ length: 10 }, (_, i) => ({ lo: i * 500, hi: (i + 1) * 500, count: 0 }));
  for (const r of cleaned) {
    const idx = Math.min(9, Math.floor(r.response_time_ms / 500));
    bins[idx].count++;
  }
  const maxBin = Math.max(...bins.map(b => b.count));
  let bars = '';
  bins.forEach((b, i) => {
    const x = 70 + i * 78;
    const h = (b.count / maxBin) * 240;
    const y = 360 - h;
    bars += `
      <rect x="${x}" y="${y.toFixed(1)}" width="62" height="${h.toFixed(1)}" rx="4" fill="${b.hi > 4500 ? COLORS.warning : COLORS.primary}" opacity="0.88"/>
      <text x="${x + 31}" y="${y - 8}" fill="${COLORS.text}" font-size="12" text-anchor="middle" font-family="Segoe UI, sans-serif">${b.count}</text>
      <text x="${x + 31}" y="382" fill="${COLORS.muted}" font-size="11" text-anchor="middle" font-family="Segoe UI, sans-serif">${b.lo}-${b.hi}</text>
    `;
  });
  const sRT = summary.numeric_summary.response_time_ms;
  const svg3 = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
    <rect width="${W}" height="${H}" fill="${COLORS.bg}" rx="12"/>
    <text x="32" y="36" fill="${COLORS.text}" font-size="20" font-weight="700" font-family="Segoe UI, sans-serif">LLM Response Latency Distribution (ms)</text>
    <text x="32" y="58" fill="${COLORS.muted}" font-size="13" font-family="Segoe UI, sans-serif">Mean: ${sRT.mean} ms • Median: ${sRT.median} ms • P95: ${sRT.p95} ms • Max: ${sRT.max} ms (Amber = &gt;4500 ms tail)</text>
    <line x1="55" y1="360" x2="855" y2="360" stroke="${COLORS.grid}" stroke-width="1.5"/>
    ${bars}
    <text x="455" y="415" fill="${COLORS.muted}" font-size="12" text-anchor="middle" font-family="Segoe UI, sans-serif">Response Latency Bucket (milliseconds)</text>
  </svg>`;
  fs.writeFileSync(path.join(FIG_DIR, 'response_time_distribution.svg'), svg3, 'utf8');
}

// Chart 4: Multi-Turn Conversation Depth vs Escalation Rate & Confidence
{
  const W = 900, H = 440;
  const turns = Object.entries(byTurn).map(([t, v]) => ({ turn: Number(t), ...v }));
  const maxTurnCount = Math.max(...turns.map(t => t.count));
  let bars = '';
  let linePts = [];
  turns.forEach((t, i) => {
    const x = 75 + i * 78;
    const h = (t.count / maxTurnCount) * 230;
    const y = 355 - h;
    const escY = 355 - (t.escalation_rate_pct / 20) * 230;
    linePts.push(`${x + 25},${escY.toFixed(1)}`);
    bars += `
      <rect x="${x}" y="${y.toFixed(1)}" width="50" height="${h.toFixed(1)}" rx="4" fill="${COLORS.secondary}" opacity="0.55"/>
      <text x="${x + 25}" y="378" fill="${COLORS.muted}" font-size="12" text-anchor="middle" font-family="Segoe UI, sans-serif">Turn ${t.turn}</text>
      <text x="${x + 25}" y="${y - 6}" fill="${COLORS.muted}" font-size="11" text-anchor="middle" font-family="Segoe UI, sans-serif">n=${t.count}</text>
    `;
  });
  let dots = turns.map((t, i) => {
    const x = 75 + i * 78 + 25;
    const escY = 355 - (t.escalation_rate_pct / 20) * 230;
    return `<circle cx="${x}" cy="${escY.toFixed(1)}" r="5" fill="${COLORS.accent}" stroke="${COLORS.bg}" stroke-width="2"/>
            <text x="${x}" y="${escY - 12}" fill="${COLORS.accent}" font-size="11" font-weight="600" text-anchor="middle" font-family="Segoe UI, sans-serif">${t.escalation_rate_pct}%</text>`;
  }).join('');

  const svg4 = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
    <rect width="${W}" height="${H}" fill="${COLORS.bg}" rx="12"/>
    <text x="32" y="36" fill="${COLORS.text}" font-size="20" font-weight="700" font-family="Segoe UI, sans-serif">Conversation Turn Depth vs. Escalation Rate</text>
    <text x="32" y="58" fill="${COLORS.muted}" font-size="13" font-family="Segoe UI, sans-serif">Bars: Turn Sample Volume (1-10) • Line: Escalation Rate (%) across Conversation Memory Depth</text>
    <line x1="60" y1="355" x2="860" y2="355" stroke="${COLORS.grid}" stroke-width="1.5"/>
    ${bars}
    <polyline fill="none" stroke="${COLORS.accent}" stroke-width="3" points="${linePts.join(' ')}"/>
    ${dots}
  </svg>`;
  fs.writeFileSync(path.join(FIG_DIR, 'turn_depth_escalation.svg'), svg4, 'utf8');
}

console.log('Generated 4 SVG visualizations in reports/figures/');
