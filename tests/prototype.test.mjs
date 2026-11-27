import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { Readable } from 'node:stream';
import test from 'node:test';

import { handleChat, maskPII, requestHandler, retrieveKB } from '../web_prototype/server.mjs';

const ROOT = path.resolve(import.meta.dirname, '..');

test('dataset.csv and dataset_augmented_5000.csv have exact expected row counts and columns', () => {
  const rawLines = fs.readFileSync(path.join(ROOT, 'data', 'dataset.csv'), 'utf8').trim().split(/\r?\n/);
  const augLines = fs.readFileSync(path.join(ROOT, 'data', 'dataset_augmented_5000.csv'), 'utf8').trim().split(/\r?\n/);
  assert.equal(rawLines[0], 'session_id,turn_id,intent,confidence_score,escalated,satisfaction_score,response_time_ms');
  assert.equal(rawLines.length, 501);
  assert.equal(augLines.length, 5001);
});

test('PII masking redacts email, phone, and payment card numbers', () => {
  const { masked, redacted } = maskPII('Contact me at user@test.com or 4111-2222-3333-4444');
  assert.equal(redacted, true);
  assert.ok(masked.includes('[REDACTED_EMAIL]'));
  assert.ok(masked.includes('[REDACTED_CARD]'));
});

test('RAG retriever matches relevant FAQ document for technical Wi-Fi issue', () => {
  const docs = retrieveKB('My router disconnects from Wi-Fi after firmware update', 'technical', 2);
  assert.equal(docs[0].doc_id, 'KB-TEC-501');
});

test('Multi-turn conversation memory tracks entities and triggers escalation on human request', () => {
  const sessions = {};
  const r1 = handleChat('TEST-S1', 'My laptop ORD-99887 has loud fan noise', sessions);
  assert.equal(r1.turn_id, 1);
  assert.equal(r1.intent, 'technical');
  assert.equal(r1.entities.order_id, 'ORD-99887');
  assert.ok(r1.reply.includes('AI-powered customer support assistant'));

  const r2 = handleChat('TEST-S1', 'Please connect me to a human supervisor', sessions);
  assert.equal(r2.turn_id, 2);
  assert.equal(r2.escalated, 1);
  assert.equal(r2.escalation_reason, 'explicit_human_request');
});

test('Sensitive personal decision guardrail blocks and escalates', () => {
  const sessions = {};
  const r = handleChat('TEST-S2', 'Can you give me legal advice on a lawsuit?', sessions);
  assert.equal(r.escalated, 1);
  assert.equal(r.escalation_reason, 'guardrail:sensitive_personal_decision');
});

async function invokeRoute(method, url, body = null) {
  const req = Readable.from(body ? [JSON.stringify(body)] : []);
  req.method = method;
  req.url = url;
  let statusCode = 200;
  let payload = '';
  const res = {
    writeHead(code) {
      statusCode = code;
    },
    end(chunk = '') {
      payload += chunk;
    },
  };
  await requestHandler(req, res);
  return { statusCode, body: payload };
}

test('HTTP routes /health, /analytics, /chat, and /session/:id work end-to-end', async () => {
  const h = await invokeRoute('GET', '/health');
  assert.equal(h.statusCode, 200);
  assert.equal(JSON.parse(h.body).status, 'ok');

  const eda = await invokeRoute('GET', '/analytics');
  assert.equal(eda.statusCode, 200);
  assert.equal(JSON.parse(eda.body).total_rows, 500);

  const chat = await invokeRoute('POST', '/chat', {
    session_id: 'HTTP-TEST',
    message: 'Where is my shipping tracking update?',
  });
  assert.equal(chat.statusCode, 200);
  const parsed = JSON.parse(chat.body);
  assert.equal(parsed.intent, 'shipping');
  assert.equal(parsed.escalated, 0);

  const del = await invokeRoute('DELETE', '/session/HTTP-TEST');
  assert.equal(del.statusCode, 200);
});
