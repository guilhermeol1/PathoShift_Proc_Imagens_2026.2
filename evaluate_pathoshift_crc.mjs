#!/usr/bin/env node
import fs from 'node:fs';

function argument(name) {
  const index = process.argv.indexOf(name);
  if (index < 0 || !process.argv[index + 1]) throw new Error(`Argumento obrigatório: ${name}`);
  return process.argv[index + 1];
}

function parseCsv(text) {
  const rows = [];
  let row = [], field = '', quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') { field += '"'; i += 1; }
      else if (char === '"') quoted = false;
      else field += char;
    } else if (char === '"') quoted = true;
    else if (char === ',') { row.push(field); field = ''; }
    else if (char === '\n') { row.push(field.replace(/\r$/, '')); rows.push(row); row = []; field = ''; }
    else field += char;
  }
  if (field || row.length) { row.push(field); rows.push(row); }
  const [header, ...body] = rows;
  return body.filter(values => values.some(Boolean)).map(values => Object.fromEntries(header.map((name, index) => [name, values[index] ?? ''])));
}

function usage() {
  console.error('Uso: node evaluate_pathoshift_crc.mjs --manifest arquivo.csv --predictions previsoes.csv --output metricas.json');
  process.exit(2);
}

try {
  const manifestPath = argument('--manifest');
  const predictionsPath = argument('--predictions');
  const outputPath = argument('--output');
  const manifest = parseCsv(fs.readFileSync(manifestPath, 'utf8'));
  const predictions = parseCsv(fs.readFileSync(predictionsPath, 'utf8'));
  if (!manifest.length || !predictions.length) throw new Error('Manifesto ou predições estão vazios.');
  for (const column of ['image_id', 'label']) if (!(column in manifest[0])) throw new Error(`Manifesto sem a coluna ${column}.`);
  for (const column of ['image_id', 'predicted_label', 'confidence']) if (!(column in predictions[0])) throw new Error(`Predições sem a coluna ${column}.`);

  const expected = new Map(manifest.map(row => [row.image_id, row.label]));
  if (expected.size !== manifest.length) throw new Error('O manifesto contém image_id duplicado.');
  const received = new Map();
  for (const row of predictions) {
    if (received.has(row.image_id)) throw new Error(`image_id duplicado nas predições: ${row.image_id}`);
    if (!expected.has(row.image_id)) throw new Error(`image_id desconhecido: ${row.image_id}`);
    const confidence = Number(row.confidence);
    if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) throw new Error(`confidence inválida para ${row.image_id}`);
    received.set(row.image_id, row.predicted_label);
  }
  if (received.size !== expected.size) throw new Error(`Quantidade incorreta de predições: esperadas ${expected.size}, recebidas ${received.size}.`);

  const labels = [...new Set(expected.values())].sort();
  const confusion = Object.fromEntries(labels.map(actual => [actual, Object.fromEntries(labels.map(predicted => [predicted, 0]))]));
  let correct = 0;
  for (const [id, actual] of expected) {
    const predicted = received.get(id);
    if (!labels.includes(predicted)) throw new Error(`Classe prevista inválida para ${id}: ${predicted}`);
    confusion[actual][predicted] += 1;
    if (actual === predicted) correct += 1;
  }
  const byClass = {};
  for (const label of labels) {
    const tp = confusion[label][label];
    const fp = labels.reduce((sum, actual) => sum + (actual === label ? 0 : confusion[actual][label]), 0);
    const fn = labels.reduce((sum, predicted) => sum + (predicted === label ? 0 : confusion[label][predicted]), 0);
    const precision = tp + fp ? tp / (tp + fp) : 0;
    const recall = tp + fn ? tp / (tp + fn) : 0;
    byClass[label] = { precision, recall, f1: precision + recall ? (2 * precision * recall) / (precision + recall) : 0, support: tp + fn };
  }
  const metrics = { samples: expected.size, accuracy: correct / expected.size, f1_macro: labels.reduce((sum, label) => sum + byClass[label].f1, 0) / labels.length, by_class: byClass, confusion_matrix: confusion };
  fs.writeFileSync(outputPath, `${JSON.stringify(metrics, null, 2)}\n`);
  console.log(JSON.stringify(metrics, null, 2));
} catch (error) {
  console.error(`Erro: ${error.message}`);
  usage();
}
