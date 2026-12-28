import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { predict } from '../web/model.js';

const readJson = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));
const model = readJson('../web/model.json');
const expected = readJson('expected.json');

test('matches scikit-learn for every Cleveland patient', () => {
  assert.equal(expected.length, 303);
  for (const { patient, risk } of expected) {
    assert.ok(Math.abs(predict(model, patient).risk - risk) < 1e-9);
  }
});

test('the parts add up to the total', () => {
  const { risk, parts } = predict(model, expected[0].patient);
  const sum = Object.values(parts).reduce((a, b) => a + b, model.intercept);
  assert.ok(Math.abs(sum - Math.log(risk / (1 - risk))) < 1e-9);
});
