const slides = [...document.querySelectorAll('.slides > section')];
const chapters = new Map();

for (const slide of slides) {
  const { chapter, topic } = slide.dataset;
  if (!chapters.has(chapter)) chapters.set(chapter, new Map());
  const topics = chapters.get(chapter);
  if (!topics.has(topic)) topics.set(topic, []);
  topics.get(topic).push(slide);
}

slides.forEach((slide, index) => {
  const footer = document.createElement('footer');
  footer.className = 'slide-footer';
  const bar = document.createElement('nav');
  bar.className = 'progress-segments';
  bar.setAttribute('aria-label', 'Lecture sections');

  let first = 0;
  for (const [chapter, topics] of chapters) {
    const group = document.createElement('a');
    group.className = 'progress-chapter';
    group.href = '#/' + slides[first].id;
    group.setAttribute('aria-label', chapter);
    if (chapter === slide.dataset.chapter) group.setAttribute('aria-current', 'true');

    let count = 0;
    for (const topicSlides of topics.values()) {
      const segment = document.createElement('span');
      const length = topicSlides.length;
      const completed = Math.max(0, Math.min(index - first - count + 1, length));
      segment.style.flex = length;
      segment.style.setProperty('--completion', `${100 * completed / length}%`);
      group.append(segment);
      count += length;
    }
    group.style.flex = count;
    bar.append(group);
    first += count;
  }

  const labels = document.createElement('div');
  labels.className = 'footer-labels';
  const location = document.createElement('span');
  location.textContent = `${slide.dataset.chapter} / ${slide.dataset.topic}`;
  const slideNumber = document.createElement('span');
  slideNumber.className = 'footer-number';
  slideNumber.textContent = `${index + 1} / ${slides.length}`;
  labels.append(location, slideNumber);
  footer.append(bar, labels);
  slide.append(footer);
});

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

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
  display: 'grid',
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
