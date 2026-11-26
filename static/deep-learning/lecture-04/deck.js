/* Interactive examples use fixed toy data so they behave the same offline. */
const palette = {
  ink: '#162d3c',
  muted: '#4f646f',
  line: '#d4dfe3',
  teal: '#087572',
  red: '#ac313b',
  blue: '#225d9c',
  gold: '#815611'
};

function plot(canvas) {
  const context = canvas.getContext('2d');

  function line(x1, y1, x2, y2, color, dashed = false) {
    context.strokeStyle = color;
    context.lineWidth = 2;
    context.setLineDash(dashed ? [6, 7] : []);
    context.beginPath();
    context.moveTo(x1, y1);
    context.lineTo(x2, y2);
    context.stroke();
  }

  function label(value, x, y, color = palette.ink, align = 'left') {
    context.fillStyle = color;
    context.font = '22px "Source Sans Pro", Helvetica, sans-serif';
    context.textAlign = align;
    context.fillText(value, x, y);
  }

  function point(x, y, radius, color) {
    context.fillStyle = color;
    context.beginPath();
    context.arc(x, y, radius, 0, 2 * Math.PI);
    context.fill();
  }

  return { context, line, label, point };
}

function drawSimilarity() {
  const {line, label, point} = plot(document.getElementById('similarity-chart'));
  const query = [365, 217];
  const passport = [432, 125];
  const wallet = [145, 178];
  line(58, 285, 615, 285, palette.line);
  line(58, 285, 58, 27, palette.line);
  label('Toy feature 1', 611, 318, palette.muted, 'right');
  label('Toy feature 2', 22, 25, palette.muted);
  line(...query, ...passport, palette.gold, true);
  line(...query, ...wallet, palette.line, true);
  point(...passport, 10, palette.red);
  point(...wallet, 10, palette.blue);
  point(...query, 10, palette.gold);
  label('Alice + passport', 432, 103, palette.red, 'center');
  label('Alice + wallet', 145, 155, palette.blue, 'center');
  label('Alice + travel document', 365, 256, palette.gold, 'center');
}

function connectSoftmax(id, temperatureId, scores, result) {
  const demo = document.getElementById(id);
  const slider = document.getElementById(temperatureId);
  const bars = demo.querySelectorAll('.bar');
  const weights = demo.querySelectorAll('.weight output');
  const temperature = demo.querySelector('.control output');

  function update() {
    const tau = slider.valueAsNumber;
    const probabilities = softmax(scores, tau);
    const labels = probabilities.map(value => value.toFixed(2));
    for (const [index, probability] of probabilities.entries()) {
      bars[index].style.setProperty('--weight', `${100 * probability}%`);
      weights[index].value = labels[index];
    }
    temperature.value = tau.toFixed(2);
    if (result) result.textContent = `y ≈ (${labels.join(', ')})`;
  }

  slider.addEventListener('input', update);
  update();
}

const byId = id => document.getElementById(id);

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function softmax(scores, temperature = 1) {
  const max = Math.max(...scores);
  const exponents = scores.map(score => Math.exp((score - max) / temperature));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return exponents.map(value => value / total);
}

function drawCurve(context, points, color, width = 3) {
  context.strokeStyle = color;
  context.lineWidth = width;
  context.setLineDash([]);
  context.beginPath();
  points.forEach(([x, y], i) => i ? context.lineTo(x, y) : context.moveTo(x, y));
  context.stroke();
}

function drawGaussians() {
  const {context, line, label} = plot(byId('gaussian-chart'));
  line(52, 228, 601, 228, palette.line);
  line(326, 36, 326, 228, palette.gold, true);
  for (const [sigma, color] of [[.65, palette.teal], [1.5, palette.blue]]) {
    const samples = Array.from({length: 201}, (_, i) => {
      const x = -5 + i / 20;
      return [326 + x * 53, 228 - 178 * Math.exp(-.5 * (x / sigma) ** 2)];
    });
    drawCurve(context, samples, color);
  }
  label('Narrow σ', 174, 92, palette.teal);
  label('Wide σ', 460, 162, palette.blue);
  label('query x', 326, 260, palette.gold, 'center');
}

function connectKernelSmoothing() {
  const canvas = byId('kernel-chart');
  const queryControl = byId('kernel-query');
  const bandwidth = byId('kernel-bandwidth');
  const {context, line, label, point} = plot(canvas);
  const observations = [[.8, 1.9], [2, 3.4], [3.4, 2.5], [4.6, 4.3], [5.8, 3.5], [7.3, 5.0], [9.2, 4.2]];
  const sx = x => 52 + 56.2 * x;
  const sy = y => 216 - 33 * y;
  function update() {
    const x = queryControl.valueAsNumber;
    const sigma = bandwidth.valueAsNumber;
    const weightsAt = q => softmax(observations.map(([j]) => -.5 * ((q - j) / sigma) ** 2));
    const estimate = weights => observations.reduce((sum, [, y], i) => sum + y * weights[i], 0);
    const weights = weightsAt(x);
    const y = estimate(weights);

    context.clearRect(0, 0, canvas.width, canvas.height);
    line(52, 216, 614, 216, palette.line);
    line(52, 36, 52, 216, palette.line);
    line(sx(x), 34, sx(x), 216, palette.gold, true);
    drawCurve(context, Array.from({length: 201}, (_, i) => [sx(i / 20), sy(estimate(weightsAt(i / 20)))]), palette.blue);
    label('Observed values and estimated curve', 52, 25, palette.muted);
    label('Input location x', 614, 244, palette.muted, 'right');
    label('Weights at query x', 52, 268, palette.muted);
    line(52, 313, 614, 313, palette.line);

    for (const [i, [key, value]] of observations.entries()) {
      point(sx(key), sy(value), 5 + 9 * weights[i], palette.teal);
      context.fillStyle = palette.teal;
      context.fillRect(sx(key) - 12, 313 - 34 * weights[i], 24, 34 * weights[i]);
      label(weights[i].toFixed(2), sx(key), 336, palette.muted, 'center');
    }
    context.save();
    context.translate(sx(x), sy(y));
    context.rotate(Math.PI / 4);
    context.fillStyle = palette.gold;
    context.fillRect(-7, -7, 14, 14);
    context.restore();
    byId('kernel-readout').value = `x = ${x.toFixed(1)}, ŷ = ${y.toFixed(2)}`;
    byId('bandwidth-readout').value = sigma.toFixed(2);
  }
  for (const control of [queryControl, bandwidth]) control.addEventListener('input', update);
  return update;
}

function drawScaling() {
  const {line, label, point} = plot(byId('scaling-chart'));
  const sx = exponent => 78 + (exponent - 3.5) * 90;
  const sy = loss => 330 - (loss - 2) * 65;
  for (const loss of [2, 3, 4, 5, 6]) {
    line(78, sy(loss), 601, sy(loss), palette.line);
    label(loss, 61, sy(loss) + 7, palette.muted, 'right');
  }
  for (const [exponent, tick] of [[4, '10k'], [5, '100k'], [6, '1M'], [7, '10M'], [8, '100M'], [9, '1B']]) {
    line(sx(exponent), 72, sx(exponent), 332, palette.line);
    label(tick, sx(exponent), 359, palette.muted, 'center');
  }
  line(78, 64, 78, 331, palette.muted);
  line(78, 331, 601, 331, palette.muted);
  // Digitized approximately from the right panel of Kaplan et al., Figure 1.
  const observations = [[3.78, 5.92], [4.74, 4.92], [5, 4.70], [5.77, 4.12], [6.37, 3.74],
    [7.02, 3.36], [7.59, 3.02], [8.18, 2.74], [8.86, 2.45], [9.18, 2.29]];
  for (const [exponent, loss] of observations) point(sx(exponent), sy(loss), 5, palette.teal);
  label('Held-out loss', 77, 42, palette.muted);
  label('Parameters, excluding embeddings', 601, 393, palette.muted, 'right');
}

function renderMatrix(target, rows, columns, getCell, query = -1) {
  const table = element('table', undefined, 'attention-matrix');
  table.setAttribute('aria-label', 'Queries down the rows and keys across the columns');
  const header = table.createTHead().insertRow();
  for (const column of ['Q / K', ...columns]) {
    const heading = element('th', column);
    heading.scope = 'col';
    header.append(heading);
  }
  const body = table.createTBody();
  rows.forEach((row, i) => {
    const tr = body.insertRow();
    if (i === query) tr.classList.add('q-row');
    const heading = element('th', row);
    heading.scope = 'row';
    tr.append(heading);
    columns.forEach((_, j) => {
      const cell = getCell(i, j);
      const td = element('td', cell.text, cell.className);
      if (cell.strength !== undefined) td.style.setProperty('--strength', cell.strength);
      tr.append(td);
    });
  });
  target.replaceChildren(table);
}

const sampleTokens = ['Alice', 'packs', 'her', 'passport', 'in', 'red', 'suitcase'];
const queryIndex = 2;
const scoreRows = [
  [3, 0, 1, 0, 0, 1, 1],
  [2, 3, 0, 2, 0, 0, 1],
  [3, 1, 0, 3, 0, 2, 3],
  [2, 1, 3, 2, 0, 1, 2],
  [1, 2, 1, 3, 2, 2, 3],
  [1, 0, 0, 3, 0, 2, 3],
  [1, 0, 1, 2, 0, 3, 2]
];

function updateTeachingMatrices(print = false) {
  for (const [grid, causal, slideId] of [['attention-grid', false, 'attention-equation'], ['causal-grid', true, 'causal-mask']]) {
    const slide = byId(slideId);
    const visible = index => print || Boolean(slide.querySelector(`.fragment[data-fragment-index="${index}"].visible`));
    const applyMask = causal && visible(0);
    const values = scoreRows.map((scores, i) => softmax(scores.map((score, j) => applyMask && j > i ? -Infinity : score)));
    renderMatrix(byId(grid), sampleTokens, sampleTokens, (i, j) => {
      const normalized = visible(1) || (!causal && visible(0) && i === queryIndex);
      const future = applyMask && j > i;
      return {
        text: normalized ? values[i][j].toFixed(2) : future ? '−∞' : scoreRows[i][j],
        className: future ? 'future' : normalized ? 'normalized' : '',
        strength: normalized ? values[i][j] : undefined
      };
    }, queryIndex);
  }
}

function initializeFooters() {
  const slides = [...document.querySelectorAll('.slides > section')];
  const chapters = new Map();
  for (const slide of slides) {
    const {chapter, topic} = slide.dataset;
    if (!chapters.has(chapter)) chapters.set(chapter, new Map());
    const topics = chapters.get(chapter);
    if (!topics.has(topic)) topics.set(topic, {first: slides.indexOf(slide), count: 0});
    topics.get(topic).count++;
  }
  slides.forEach((slide, index) => {
    const footer = element('footer', undefined, 'slide-footer');
    const bar = element('div', undefined, 'progress-segments');
    bar.setAttribute('aria-hidden', 'true');
    for (const topics of chapters.values()) {
      const group = element('div', undefined, 'progress-chapter');
      let length = 0;
      for (const {first, count} of topics.values()) {
        const segment = element('span');
        const completed = Math.max(0, Math.min(index - first + 1, count));
        segment.style.flex = String(count);
        segment.style.setProperty('--completion', `${100 * completed / count}%`);
        group.append(segment);
        length += count;
      }
      group.style.flex = String(length);
      bar.append(group);
    }
    const labels = element('div', undefined, 'footer-labels');
    labels.append(element('span', `${slide.dataset.chapter}  /  ${slide.dataset.topic}`),
      element('span', `${index + 1} / ${slides.length}`, 'footer-number'));
    footer.append(bar, labels);
    slide.append(footer);
  });
}

const displayToken = token => token.replace(/^ /, '␣').replaceAll('\n', '↵');

function connectHeadComparison() {
  const {checkpoint, revision, layer, heads, prompts} = gpt2Examples.attention;
  const choice = byId('head-prompt-choice');
  const selected = [0, 3, 6, 7, 10, 13, 14, 16, 19, 24, 43];
  const max = Math.max(...Object.values(prompts).flatMap(run =>
    run.weights.flatMap(matrix => selected.map(index => matrix.at(-1)[index]))));
  function update() {
    const {prompt, tokens, ids, weights} = prompts[choice.value];
    byId('head-provenance').textContent = `${checkpoint} · ${revision.slice(0, 7)} · layer ${layer} · final “her” query · zero-based indices`;
    byId('head-prompt').textContent = prompt;
    const grid = byId('head-maps');
    grid.style.setProperty('--key-columns', selected.length + 1);
    grid.replaceChildren(element('strong', 'Keys', 'head-label'));
    for (const i of selected) {
      const label = element('span', `${i} ${tokens[i].trim()}`, 'head-word');
      label.title = `Key ${i}, token ID ${ids[i]}, ${displayToken(tokens[i])}`;
      grid.append(label);
    }
    grid.append(element('span', 'Other keys', 'head-word'));
    weights.forEach((matrix, i) => {
      const row = matrix.at(-1);
      grid.append(element('strong', `Head ${heads[i]}`, 'head-label'));
      for (const j of selected) {
        const value = row[j];
        const cell = element('span', (100 * value).toFixed(1) + '%', 'head-cell');
        const strength = value / max;
        cell.style.background = `hsl(178 48% ${95 - 67 * strength}%)`;
        if (strength > .61) cell.style.color = 'white';
        cell.title = `Head ${heads[i]} at key ${j}: ${value}`;
        grid.append(cell);
      }
      const rest = row.reduce((sum, weight, index) => sum + (selected.includes(index) ? 0 : weight), 0);
      grid.append(element('span', (100 * rest).toFixed(1) + '%', 'head-cell'));
    });
    const scale = element('div', undefined, 'head-scale');
    scale.append(element('span', '0%'), element('span', undefined, 'gradient'),
      element('span', (100 * max).toFixed(1) + '% · selected keys shown individually'));
    byId('head-example').querySelector('.head-scale')?.remove();
    grid.after(scale);
  }
  choice.addEventListener('change', update);
  update();
}

function renderGrid(target, size, kind) {
  const namespace = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(namespace, 'svg');
  svg.setAttribute('viewBox', `0 0 ${size} ${size}`);
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', `${size} by ${size} ${kind} grid, queries down and keys across`);
  svg.setAttribute('shape-rendering', 'crispEdges');
  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      const cell = document.createElementNS(namespace, 'rect');
      cell.setAttribute('x', j);
      cell.setAttribute('y', i);
      cell.setAttribute('width', 1);
      cell.setAttribute('height', 1);
      if (kind === 'causal') {
        cell.setAttribute('fill', j > i ? '#e4e9eb' : i === size - 1 ? '#be8c30' : '#78aeac');
      } else {
        cell.setAttribute('fill', i < 4 && j < 4 ? '#55a6a2' : '#e4efef');
      }
      cell.setAttribute('stroke', '#f7f9f9');
      cell.setAttribute('stroke-width', kind === 'causal' ? '.045' : '.085');
      svg.append(cell);
    }
  }
  target.replaceChildren(svg);
}

function connectDecoding() {
  const data = gpt2Examples.decoding;
  const mode = byId('decode-mode');
  const next = byId('decode-next');
  const temperature = byId('decoding-temperature');
  let completed = 0;
  function update() {
    const path = data[mode.value];
    const prefix = byId('decode-prefix');
    prefix.replaceChildren(document.createTextNode(data.prefix));
    for (const step of path.slice(0, completed)) {
      prefix.append(element('strong', step.topTokens.find(token => token.id === step.chosen).text));
    }
    renderGrid(byId('decoding-grid'), data.tokens.length + completed, 'causal');
    const step = path[completed];
    const panel = byId('decode-options');
    panel.replaceChildren();
    const tau = temperature.valueAsNumber;
    byId('decode-temperature-readout').value = tau.toFixed(2);
    byId('decode-stage').textContent = step ? `Next token · step ${completed + 1}` : 'Three tokens generated';
    next.disabled = !step;
    const note = mode.value === 'sampled'
      ? `Measured logits. Top-12 probability preview. Recorded path used τ = 0.90 and seed ${data.seed}.`
      : 'Measured logits. Top-12 probability preview. Greedy always takes the highest score.';
    byId('decode-note').textContent = note;
    if (!step) {
      panel.append(element('p', 'Reset or switch paths to compare the choices.', 'detail'));
      return;
    }
    const probability = softmax(step.topLogits, tau);
    for (const candidate of step.candidates) {
      const p = probability[step.topTokens.findIndex(token => token.id === candidate.id)];
      const row = element('div', undefined, 'decode-candidate');
      const track = element('span', undefined, 'track');
      const bar = element('span', undefined, 'bar owner');
      bar.style.setProperty('--weight', `${100 * p}%`);
      track.append(bar);
      row.append(element('code', displayToken(candidate.text)), track, element('span', (100 * p).toFixed(1) + '%'));
      panel.append(row);
    }
  }
  function reset() {
    completed = 0;
    update();
  }
  mode.addEventListener('change', reset);
  byId('decode-reset').addEventListener('click', reset);
  temperature.addEventListener('input', update);
  next.addEventListener('click', () => {
    completed++;
    update();
  });
  update();
}

for (const button of document.querySelectorAll('.kernel-properties button')) {
  button.addEventListener('keydown', event => {
    if (event.key === ' ' || event.key === 'Enter') event.stopPropagation();
  });
  button.addEventListener('click', () => {
    const expanded = button.getAttribute('aria-expanded') === 'true';
    button.setAttribute('aria-expanded', String(!expanded));
  });
}

initializeFooters();
connectSoftmax('retrieval-demo', 'retrieval-temperature', [1, 1, 0], byId('retrieval-output'));
const updateKernel = connectKernelSmoothing();
connectHeadComparison();
connectDecoding();

for (const token of gpt2Examples.tokens) {
  const chip = element('span', displayToken(token.text), 'token-chip');
  chip.append(element('small', token.id));
  byId('real-tokenization').append(chip);
}
byId('passport-id').textContent = gpt2Examples.tokens.at(-1).id;
const logitsPrefix = gpt2Examples.decoding.prefix;
const lastPiece = gpt2Examples.decoding.tokens.at(-1).text;
byId('logits-prefix').append(document.createTextNode(logitsPrefix.slice(0, -lastPiece.length)),
  element('strong', lastPiece), document.createTextNode(' …'));
for (const token of gpt2Examples.decoding.greedy[0].candidates) {
  byId('next-token-options').append(element('div', `${displayToken(token.text)} · ${(100 * token.probability).toFixed(1)}%`));
}
const demoCell = (i, j) => ({text: '·', className: 'normalized', strength: i === j ? .8 : .12});
renderMatrix(byId('self-grid'), ['Alice', 'packs', 'passport'], ['Alice', 'packs', 'passport'], demoCell);
renderMatrix(byId('cross-grid'), ['Alice', 'range'], ['Alice', 'packs', 'passport'], demoCell);
renderMatrix(byId('vision-language-grid'), ['Alice', 'range'], ['Alice', 'packs', 'passport'], demoCell);
renderMatrix(byId('vision-feature-grid'), ['Object 1', 'Object 2'], ['Image 1', 'Image 2', 'Image 3', 'Image 4'], demoCell);
for (const grid of document.querySelectorAll('.score-grid')) renderGrid(grid, Number(grid.dataset.size), 'dense');

document.fonts.ready.then(() => {
  drawSimilarity();
  drawGaussians();
  drawScaling();
  updateKernel();
});

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const printMode = new URLSearchParams(window.location.search).has('print-pdf');
updateTeachingMatrices(printMode);
for (const event of ['ready', 'slidechanged', 'fragmentshown', 'fragmenthidden']) {
  Reveal.on(event, () => updateTeachingMatrices(printMode));
}
Reveal.initialize({
  width: 1280,
  height: 720,
  margin: 0.035,
  center: false,
  hash: true,
  controls: true,
  controlsTutorial: false,
  progress: false,
  slideNumber: false,
  display: 'block',
  navigationMode: 'linear',
  transition: reduceMotion ? 'none' : 'fade',
  backgroundTransition: reduceMotion ? 'none' : 'fade',
  pdfSeparateFragments: false,
  katex: {
    local: '../vendor/katex-0.19.1',
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  },
  plugins: [RevealNotes, RevealMath.KaTeX]
});
