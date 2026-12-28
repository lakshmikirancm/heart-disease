import { predict } from './model.js';

const form = document.getElementById('form');
const answer = document.getElementById('answer');
const note = document.getElementById('note');
const people = document.getElementById('people');
const list = document.getElementById('parts');
const accuracy = document.getElementById('accuracy');

const labels = {
  age: 'Age',
  sex: 'Sex',
  cp: 'Chest pain',
  trestbps: 'Blood pressure',
  chol: 'Cholesterol',
  thalach: 'Highest heart rate',
  oldpeak: 'ST depression',
  exang: 'Exercise angina',
  fbs: 'Blood sugar',
  restecg: 'Resting ECG',
};

const LONGEST_BAR = Math.log(6); // anything past ×6 or ×1/6 fills its side

for (let i = 0; i < 100; i++) people.append(document.createElement('i'));

const percent = (x) => `${Math.round(x * 100)}%`;

function midSentence(feature) {
  const label = labels[feature];
  return label.startsWith('ST') ? label : label.toLowerCase();
}

function readForm() {
  const patient = {};
  for (const field of form.elements) {
    const value = parseFloat(field.value);
    if (!(value >= 0)) return { missing: field.name };
    patient[field.name] = value;
  }
  return { patient };
}

function drawPeople(count) {
  [...people.children].forEach((dot, i) => dot.classList.toggle('on', i < count));
}

function makeRow(feature, part) {
  const row = document.createElement('li');
  row.innerHTML = '<span></span><span class="track" aria-hidden="true"><span class="bar"></span></span><span class="times"></span>';
  row.children[0].textContent = labels[feature];

  const bar = row.querySelector('.bar');
  bar.classList.add(part > 0 ? 'up' : 'down');
  bar.style.width = `${Math.min(1, Math.abs(part) / LONGEST_BAR) * 50}%`;

  const times = Math.exp(part);
  let digits = 1;
  if (times >= 10) digits = 0;
  if (times < 0.1) digits = 2;
  row.querySelector('.times').textContent = `×${times.toFixed(digits)}`;
  return row;
}

function update(model) {
  const { patient, missing } = readForm();
  if (missing) {
    answer.textContent = `Enter a number for ${midSentence(missing)}.`;
    note.textContent = '';
    drawPeople(0);
    list.replaceChildren();
    return;
  }

  const { risk, parts } = predict(model, patient);
  const count = Math.round(risk * 100);
  answer.textContent = `Of 100 patients like this, the model expects about ${count} to have heart disease.`;
  drawPeople(count);

  const unusual = Object.keys(model.range).filter((feature) => {
    const [lowest, highest] = model.range[feature];
    return patient[feature] < lowest || patient[feature] > highest;
  });
  note.textContent = unusual.length
    ? `This is a guess. The model never saw a patient with this ${unusual.map(midSentence).join(' or ')}.`
    : '';

  const biggestFirst = Object.entries(parts).sort(([, a], [, b]) => Math.abs(b) - Math.abs(a));
  list.replaceChildren(...biggestFirst.map(([feature, part]) => makeRow(feature, part)));
}

function showAccuracy({ cleveland, other_hospitals: { hungarian, switzerland, va } }) {
  accuracy.textContent =
    `${percent(cleveland.accuracy)} of the time on Cleveland patients it hadn’t seen. ` +
    `It found ${percent(cleveland.sensitivity)} of the people who had disease. ` +
    `At three other hospitals it was right ${percent(hungarian.accuracy)}, ` +
    `${percent(switzerland.accuracy)} and ${percent(va.accuracy)} of the time. ` +
    'At the last two most patients had disease, so saying yes to everyone would have scored ' +
    `${percent(switzerland.always_guess_commonest)} and ${percent(va.always_guess_commonest)}.`;
}

try {
  const res = await fetch('model.json');
  if (!res.ok) throw new Error(`model.json: ${res.status}`);
  const model = await res.json();
  showAccuracy(model.results);
  update(model);
  form.addEventListener('input', () => update(model));
  form.addEventListener('submit', (event) => event.preventDefault());
} catch (err) {
  console.error(err);
  answer.textContent = 'The model didn’t load. Check the README for how to start the page, then reload.';
}
