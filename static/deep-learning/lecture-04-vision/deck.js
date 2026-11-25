'use strict';

const byId = id => document.getElementById(id);
const create = (tag, className, value) => {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (value !== undefined) item.textContent = value;
  return item;
};
const evidence = window.visionEvidence || {};
const scenes = evidence.scenes || {};
const scenePath = name => `assets/${name}.png`;

function initializeFooters() {
  const slides = [...document.querySelectorAll('.slides > section')];
  const chapters = new Map();
  slides.forEach((slide, index) => {
    const {chapter, topic} = slide.dataset;
    if (!chapters.has(chapter)) chapters.set(chapter, new Map());
    const topics = chapters.get(chapter);
    if (!topics.has(topic)) topics.set(topic, {first: index, count: 0});
    topics.get(topic).count++;
  });
  slides.forEach((slide, index) => {
    const footer = create('footer', 'slide-footer');
    const bar = create('div', 'progress-segments');
    bar.setAttribute('aria-hidden', 'true');
    for (const topics of chapters.values()) {
      const group = create('div', 'progress-chapter');
      let length = 0;
      for (const {first, count} of topics.values()) {
        const segment = create('span');
        const completed = Math.max(0, Math.min(index - first + 1, count));
        segment.style.flex = String(count);
        segment.style.setProperty('--completion', `${100 * completed / count}%`);
        group.append(segment);
        length += count;
      }
      group.style.flex = String(length);
      bar.append(group);
    }
    const labels = create('div', 'footer-labels');
    labels.append(
      create('span', '', `${slide.dataset.chapter} / ${slide.dataset.topic}`),
      create('span', 'footer-number', `${String(index + 1).padStart(2, '0')} / ${slides.length}`)
    );
    footer.append(bar, labels);
    slide.append(footer);
  });
}

function buttons(id, select) {
  const items = [...byId(id).querySelectorAll('button')];
  items.forEach(button => button.addEventListener('click', () => {
    items.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    select(button.dataset.choice);
  }));
  select(items[0].dataset.choice);
}

function restartPrediction(id) {
  if (Reveal.isReady() && Reveal.getCurrentSlide().id === id) {
    Reveal.slide(Reveal.getIndices().h, 0, -1);
  }
}

function mark(element, box, size = 224) {
  const [x0, y0, x1, y1] = box;
  Object.assign(element.style, {
    left: `${100 * x0 / size}%`, top: `${100 * y0 / size}%`,
    width: `${100 * (x1 - x0) / size}%`, height: `${100 * (y1 - y0) / size}%`
  });
}

function sceneImage(name) {
  const img = create('img');
  img.src = scenePath(name);
  img.alt = scenes[name] || `Luggage stimulus ${name}`;
  return img;
}

function tone(value, min, max, alpha, signed = false) {
  const level = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const palette = signed
    ? [[35, 55, 114], [239, 246, 242], [0, 129, 109]]
    : [[248, 250, 248], [111, 182, 171], [0, 77, 70]];
  const left = level < 0.5 ? 0 : 1;
  const mix = 2 * level - left;
  const color = palette[left].map((channel, index) =>
    Math.round(channel + mix * (palette[left + 1][index] - channel))
  );
  return `rgb(${color.join(' ')} / ${alpha})`;
}

function heatmap(id, rows, cols, values, {image, scale = [0, 1], rank = [], region, alpha = 1, signed = false} = {}) {
  const host = typeof id === 'string' ? byId(id) : id;
  const cells = create('div', 'heat-cells');
  cells.style.setProperty('--rows', rows);
  cells.style.setProperty('--cols', cols);
  host.replaceChildren(...(image ? [sceneImage(image)] : []), cells);
  values.forEach(value => {
    const cell = create('span');
    cell.title = value.toFixed(4);
    cell.style.background = tone(value, ...scale, alpha, signed);
    cells.append(cell);
  });
  const overlays = create('div', 'ranks');
  if (region) {
    const regionMark = create('span', 'mark region');
    mark(regionMark, region);
    overlays.append(regionMark);
  }
  rank.forEach((index, order) => {
    const label = create('span', 'rank', order + 1);
    label.style.left = `${100 * (index % cols + 0.5) / cols}%`;
    label.style.top = `${100 * (Math.floor(index / cols) + 0.5) / rows}%`;
    overlays.append(label);
  });
  host.append(overlays);
}

function legend(id, min, max, units, digits) {
  const bar = create('b');
  if (min === -1 && max === 1) bar.className = 'signed';
  byId(id).replaceChildren(
    create('span', '', min.toFixed(digits)), bar,
    create('span', '', `${max.toFixed(digits)} ${units}`)
  );
}

function empty(id, text) {
  byId(id).replaceChildren(create('p', 'data-missing', text));
}

function start() {
  const guess = document.querySelector('#find-handle .scene-pair > :last-child .scene');
  buttons('challenge-options', target => {
    restartPrediction('find-handle');
    guess.querySelector('img').src = scenePath(target);
    guess.querySelector('img').alt = scenes[target] || target;
    guess.querySelector('figcaption').textContent = target === 'B' ? 'B · Suitcase moved' : 'D · Red scarf added';
    mark(guess.querySelector('.region'), target === 'B' ? [60, 69, 124, 89] : [46, 55, 110, 75]);
  });
  buttons('stencil-options', target => {
    const [input, response] = document.querySelectorAll('#slide-08 .scene img');
    input.src = scenePath(target);
    response.src = scenePath(`edge-${target}`);
  });
  buttons('attention-scene', target => {
    const reference = evidence.vit.queries.handle.weights;
    const scarf = evidence.vit.scarfRow;
    const scale = [0, Math.max(...reference, ...scarf)];
    const weights = target === 'A' ? reference : scarf;
    document.querySelector('#slide-09 .scene img').src = scenePath(target);
    heatmap('compare-row', 14, 14, weights, {scale});
    legend('compare-scale', ...scale, 'attention weight', 3);
  });
  const positionScene = document.querySelector('#slide-13 .scene-view');
  buttons('position-options', state => {
    positionScene.querySelectorAll('.patch-swap').forEach(item => item.remove());
    if (state === 'ordered') return;
    for (const [from, to] of [[[4, 3], [5, 9]], [[5, 9], [4, 3]]]) {
      const patch = create('span', 'patch-swap');
      patch.style.backgroundImage = `url(${scenePath('A')})`;
      patch.style.backgroundPosition = `${from[0] / 13 * 100}% ${from[1] / 13 * 100}%`;
      patch.style.left = `${to[0] / 14 * 100}%`;
      patch.style.top = `${to[1] / 14 * 100}%`;
      positionScene.append(patch);
    }
  });
  buttons('depth-options', depth => {
    const radius = Number(depth);
    const reachable = Array.from({length: 49}, (_, i) =>
      Number(Math.max(Math.abs(i % 7 - 3), Math.abs(Math.floor(i / 7) - 3)) <= radius));
    heatmap('field-local', 7, 7, reachable);
    heatmap('field-global', 7, 7, Array(49).fill(1));
  });
  const rows = [[.02,.07,.25,.20,.04,.08,.15,.05,.02,.03,.05,.04],[.04,.04,.03,.05,.01,.03,.06,.16,.15,.12,.15,.16],[.08,.08,.08,.08,.08,.08,.08,.08,.08,.08,.10,.10]];
  heatmap('cross-schematic', 3, 12, rows.flat(), {scale: [0,.25]});
  heatmap('cross-folded', 3, 4, rows[0], {scale: [0,.25]});
  const readout = evidence.vitReadout;
  buttons('vit-options', part => {
    const {weights, index, cls} = readout.queries[part];
    const x = index % 14 * 16;
    const y = Math.floor(index / 14) * 16;
    mark(byId('vit-query'), [x, y, x + 16, y + 16]);
    byId('vit-query-caption').textContent = `Patch ${index} · encoder row ${index + 1}`;
    const top = weights.map((weight, patch) => ({weight, patch}))
      .sort((a, b) => b.weight - a.weight).slice(0, 3);
    heatmap('vit-heat', 14, 14, weights, {scale: readout.scale, rank: top.map(item => item.patch)});
    byId('vit-heat').setAttribute('aria-label', `Attention from the ${part} patch; strongest weights listed alongside.`);
    byId('vit-ranking').replaceChildren(...top.map(({weight, patch}, i) => {
      const item = create('li');
      const crop = create('span', 'vit-key-crop');
      crop.style.backgroundPosition = `${patch % 14 / 13 * 100}% ${Math.floor(patch / 14) / 13 * 100}%`;
      item.append(create('span', 'vit-rank-number', i + 1), crop,
        create('span', '', `Patch ${patch}`), create('strong', '', `${(weight * 100).toFixed(1)}%`));
      return item;
    }));
    const mass = top.reduce((sum, item) => sum + item.weight, 0);
    const clsPercent = cls * 100;
    byId('vit-summary').textContent = `These three patches receive ${(mass * 100).toFixed(1)}% of the row. The class token receives ${clsPercent < 0.01 ? 'less than 0.01' : clsPercent.toFixed(2)}%.`;
  });
  if (evidence.detr) {
    const {boxes, selected, weights, rows, cols, scale, layer, threshold} = evidence.detr;
    for (const [id, predictions] of [['detr-boxes', boxes], ['cross-boxes', [selected]]]) {
      byId(id).replaceChildren(...predictions.map(({box, score, label, slot: boxSlot}, index) => {
        const item = create('span', 'mark');
        mark(item, box);
        const caption = create('span', 'box-label', `${label} · ${score.toFixed(2)}`);
        if (index === 2) {
          caption.style.bottom = 'auto';
          caption.style.top = '100%';
          item.style.borderStyle = 'dashed';
        }
        if (id === 'detr-boxes') {
          item.classList.add(`slot-box-${index}`);
          const entry = create('li', `slot-entry slot-box-${index}`, `Slot ${boxSlot} · ${label} · ${score.toFixed(2)}`);
          byId('slot-list').append(entry);
        } else {
          item.append(caption);
        }
        return item;
      }));
    }
    heatmap('detr-heat', rows, cols, weights, {image: 'A', scale, alpha:.62});
    legend('detr-scale', ...scale, 'attention weight', 3);
    byId('cross-meta').textContent = `DETR R50 · decoder layer ${layer}, mean across heads · slot ${selected.slot}, zero-indexed`;
    document.querySelector('#detections .detection-layout > :nth-child(2) figcaption').textContent = `DETR R50 · scores ≥ ${threshold.toFixed(2)}`;
  } else empty('detr-heat', 'Measured decoder example unavailable.');
  if (evidence.matches) {
    buttons('match-options', target => {
      restartPrediction('correspondence');
      const wheel = target === 'C';
      const {rgb, cosine, region} = wheel ? evidence.wheelC : evidence.matches[target];
      mark(byId('match-query'), wheel ? [28,168,42,182] : [70,56,84,70]);
      byId('match-source').textContent = wheel ? 'Source · left wheel' : 'Source · handle';
      byId('match-condition').textContent = wheel ? 'C · separately generated three-quarter view' : scenes[target];
      heatmap('rgb-heat', 16, 16, rgb.scores, {image: target, scale: [-220,0], rank: rgb.top, region, alpha:.58});
      heatmap('dino-heat', 16, 16, cosine.scores, {image: target, scale: [-1,1], rank: cosine.top, region, alpha:.58, signed:true});
      legend('rgb-scale', -220, 0, '−RGB distance (≤ −220 clipped)', 0);
      legend('dino-scale', -1, 1, 'cosine similarity', 0);
      byId('match-meta').textContent = `Dashed outline: human match region. Top 1 inside? RGB ${rgb.hit ? 'yes' : 'no'} · DINOv2 ${cosine.hit ? 'yes' : 'no'}.`;
    });
  } else {
    empty('rgb-heat', 'Scores unavailable.');
    empty('dino-heat', 'Scores unavailable.');
  }
  if (evidence.sam) {
    const overlay = create('img', 'mask-layer');
    overlay.alt = 'Highest predicted-quality mask for the selected prompt';
    byId('sam-mask').append(overlay);
    buttons('sam-options', target => {
      restartPrediction('slide-31');
      const [x, y] = target === 'shell' ? [80, 110] : [184, 130];
      mark(byId('sam-point'), [x-3, y-3, x+3, y+3]);
      overlay.src = target === 'shell' ? 'assets/sam-mask.png' : 'assets/sam-backpack.png';
    });
  }
  const film = byId('motion-film');
  const video = byId('video-grid');
  const frameNames = Array.from({length: 8}, (_, i) => `move-${i}`);
  [0, 2, 4, 7].forEach(index => {
    const frame = frameNames[index];
    const frameView = create('div', 'scene-view');
    frameView.append(sceneImage(frame));
    const figure = create('figure', 'scene');
    figure.append(frameView, create('figcaption', '', `Frame ${index + 1}`));
    film.append(figure);
  });
  buttons('video-options', direction => {
    const frames = direction === 'reverse' ? [...frameNames].reverse() : frameNames;
    video.replaceChildren(...frames.map(frame => {
      const tile = create('div');
      const frameView = create('div', 'scene-view grid14');
      frameView.dataset.frame = frame;
      frameView.append(sceneImage(frame), create('span', 'video-cell'));
      tile.append(frameView, create('span', 'frame-number', `Frame ${frameNames.indexOf(frame) + 1}`));
      return tile;
    }));
  });
  buttons('video-axis', axis => { video.dataset.axis = axis; });
  const cloud = byId('point-demo');
  // Two offset surfaces project near each other but are separated in depth.
  const samples = Array.from({length: 160}, (_, id) => {
    const x = id % 10;
    const y = Math.floor(id / 10) % 8;
    const z = (id < 80 ? 0 : 4) + 0.25 * Math.sin(x + y);
    return {id, x, y, z};
  });
  const query = samples[44];
  const distance = p => Math.hypot(p.x-query.x, p.y-query.y, p.z-query.z);
  buttons('point-options', order => {
    const records = order === 'file' ? samples : samples.map((_, i) => samples[(47*i+19) % samples.length]);
    const neighbors = records.filter(p => p.id !== query.id)
      .sort((a,b) => distance(a)-distance(b) || a.id-b.id).slice(0,4).map(p => p.id);
    const dots = records.map(p => {
      const dot = create('i', p.id === query.id ? 'selected' : neighbors.includes(p.id) ? 'near' : '');
      dot.style.left = `${9 + 7.5*p.x + 2.8*p.z}%`;
      dot.style.top = `${24 + 6.8*p.y - 3.4*p.z}%`;
      dot.title = `ID ${p.id} · (${p.x}, ${p.y}, ${p.z.toFixed(2)})`;
      return dot;
    });
    const ids = records.slice(0,3).map(p=>p.id).join(', ');
    const label = create('span', 'cloud-label', `First record IDs: ${ids} · query 44 · nearest IDs: ${neighbors.join(', ')}`);
    cloud.replaceChildren(...dots, label);
  });
}

initializeFooters();
start();
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
Reveal.initialize({
  width: 1280, height: 720, margin: 0.035, center: false, hash: true,
  controls: true, controlsTutorial: false, progress: false, slideNumber: false,
  display: 'block', navigationMode: 'linear',
  transition: reduceMotion ? 'none' : 'fade',
  backgroundTransition: reduceMotion ? 'none' : 'fade', pdfSeparateFragments: false,
  plugins: [RevealNotes]
});
