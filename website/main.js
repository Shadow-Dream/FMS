function makeElement(tag, className) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  return element;
}

function renderGallery(gallery, examples) {
  const group = gallery.dataset.gallery;
  const tabs = makeElement('div', 'gallery-tabs');
  tabs.setAttribute('role', 'tablist');
  tabs.setAttribute('aria-label', gallery.dataset.label);

  const panel = makeElement('article', 'case-panel');
  panel.id = `${group}-panel`;
  panel.setAttribute('role', 'tabpanel');
  panel.tabIndex = 0;

  const frame = makeElement('div', 'case-player');
  const video = makeElement('video');
  video.controls = true;
  video.loop = true;
  video.muted = true;
  video.playsInline = true;
  video.preload = 'none';
  video.width = 1920;
  video.height = 1080;

  const bar = makeElement('div', 'player-bar');
  const dataset = makeElement('span');
  const caseId = makeElement('span', 'case-id');
  bar.append(dataset, caseId);
  frame.append(video, bar);

  const visual = makeElement('div', 'case-visual');
  const targetDetail = makeElement('figure', 'target-detail');
  const detailLink = makeElement('a');
  detailLink.target = '_blank';
  detailLink.rel = 'noopener';
  const detailImage = makeElement('img');
  detailImage.loading = 'lazy';
  detailImage.decoding = 'async';
  const detailCaption = makeElement('figcaption');
  const detailText = makeElement('span');
  const openDetail = makeElement('a');
  openDetail.target = '_blank';
  openDetail.rel = 'noopener';
  openDetail.textContent = 'Open full size';
  detailCaption.append(detailText, ' ', openDetail);
  detailLink.append(detailImage);
  targetDetail.append(detailLink, detailCaption);
  visual.append(frame, targetDetail);

  const caption = makeElement('div', 'case-caption');
  const overview = makeElement('p', 'eyebrow');
  const heading = makeElement('h3');
  const detail = makeElement('p');
  const instruction = makeElement('div', 'instruction');
  const instructionLabel = makeElement('span');
  const prompt = makeElement('blockquote');
  instructionLabel.textContent = 'Instruction';
  instruction.append(instructionLabel, prompt);
  caption.append(overview, heading, detail, instruction);
  panel.append(visual, caption);

  let activeIndex = -1;
  const buttons = examples.map((example, index) => {
    const button = makeElement('button');
    button.id = `${group}-tab-${example.file}`;
    button.type = 'button';
    button.setAttribute('role', 'tab');
    button.setAttribute('aria-controls', panel.id);
    button.textContent = example.label;
    button.addEventListener('click', () => select(index));
    button.addEventListener('keydown', (event) => {
      let target;
      if (event.key === 'ArrowRight') target = (index + 1) % examples.length;
      if (event.key === 'ArrowLeft') target = (index + examples.length - 1) % examples.length;
      if (event.key === 'Home') target = 0;
      if (event.key === 'End') target = examples.length - 1;
      if (target === undefined) return;
      event.preventDefault();
      select(target);
      buttons[target].focus();
    });
    tabs.append(button);
    return button;
  });

  function select(index) {
    if (activeIndex === index) return;
    activeIndex = index;
    const example = examples[index];
    buttons.forEach((button, position) => {
      const selected = index === position;
      button.setAttribute('aria-selected', String(selected));
      button.tabIndex = selected ? 0 : -1;
    });
    panel.setAttribute('aria-labelledby', buttons[index].id);
    video.pause();
    video.poster = `assets/videos/${example.file}.jpg`;
    video.src = `assets/videos/${example.file}.mp4`;
    video.setAttribute('aria-label', `${example.dataset}: ${example.label}`);
    video.load();
    dataset.textContent = example.dataset;
    caseId.textContent = example.id;
    overview.textContent = example.dataset;
    heading.textContent = example.label;
    detail.textContent = example.detail || '';
    detail.hidden = !example.detail;
    prompt.textContent = example.prompt || '';
    instruction.hidden = !example.prompt;
    targetDetail.hidden = !example.closeup;
    if (example.closeup) {
      const { file, time, pose } = example.closeup;
      const description = `Target close-up at source time ${time.toFixed(2)} s`;
      detailImage.alt = `${description} for ${example.label}`;
      detailImage.src = detailLink.href = openDetail.href = `assets/videos/${file}`;
      detailText.textContent = pose
        ? `${description}. Dashed orange and solid navy show the target and generated skeletons. Lines connect corresponding joints.`
        : `${description}. Orange rings mark the targets and navy dots mark the generated joints. Lines show the projected error.`;
    } else {
      detailImage.removeAttribute('src');
    }
  }

  gallery.replaceChildren(tabs, panel);
  select(0);
}

const galleries = document.querySelectorAll('[data-gallery]');

async function loadExamples() {
  try {
    const response = await fetch('media.json?v=8', { cache: 'no-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const catalog = await response.json();
    for (const gallery of galleries) {
      const examples = catalog[gallery.dataset.gallery];
      if (examples?.length) renderGallery(gallery, examples);
    }
  } catch (error) {
    for (const gallery of galleries) {
      const message = makeElement('p', 'status-note');
      message.textContent = 'The example gallery could not be loaded.';
      gallery.replaceChildren(message);
    }
    console.error(error);
  }
}

async function loadPromptTimeline(timeline) {
  const response = await fetch('assets/captions/long-prompts.json', { cache: 'no-cache' });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const prompts = await response.json();
  const track = timeline.querySelector('.long-prompt-track');
  const status = timeline.querySelector('.long-prompt-status');
  const labels = prompts.map(({ label, prompt }) => {
    const item = makeElement('span', 'long-prompt-item');
    const text = makeElement('span', 'long-prompt-label');
    text.textContent = label;
    item.title = prompt;
    item.append(text);
    track.append(item);
    return text;
  });
  let selected = -1;

  return (second) => {
    let index = prompts.length - 1;
    while (index > 0 && prompts[index].start > second + 1e-6) index--;
    if (index === selected) return;
    track.classList.toggle('is-instant', selected < 0 || Math.abs(index - selected) > 1);
    labels[selected]?.classList.remove('is-current');
    labels[index].classList.add('is-current');
    track.style.setProperty('--prompt-offset', `${(1 - index) * 100 / 3}%`);
    status.textContent = prompts[index].prompt;
    selected = index;
    timeline.hidden = false;
  };
}

const longStreams = document.getElementById('long-streams');
const longControls = document.getElementById('long-controls');
const longComparison = document.getElementById('long-comparison');
if (longStreams && longControls && longComparison) {
  const speed = 3;
  const longPlayers = [...longStreams.querySelectorAll('video')];
  const longButton = longControls.querySelector('button');
  const comparison = longComparison.querySelector('video');
  const timeline = document.getElementById('long-prompts');
  const compact = matchMedia('(max-width: 820px)');
  const pendingSeeks = new WeakMap();
  let comparisonFile;
  let activePlayer = longPlayers[0];
  let renderPrompt = () => {};

  function updatePrompt() {
    const time = pendingSeeks.get(activePlayer) ?? activePlayer.currentTime;
    renderPrompt(activePlayer === comparison ? time * speed : time);
  }

  if (timeline) {
    loadPromptTimeline(timeline).then((render) => {
      renderPrompt = render;
      updatePrompt();
    }).catch(console.error);
  }

  for (const player of [...longPlayers, comparison]) {
    const trackPlayer = () => {
      const showingComparison = !longComparison.hidden;
      if ((player === comparison) !== showingComparison) return;
      activePlayer = player;
      updatePrompt();
    };
    player.addEventListener('play', trackPlayer);
    player.addEventListener('seeking', trackPlayer);
    player.addEventListener('timeupdate', () => {
      if (activePlayer === player) updatePrompt();
    });
  }

  function seekIndividual(player, time) {
    if (player.readyState >= HTMLMediaElement.HAVE_METADATA) {
      player.currentTime = time;
      return;
    }
    pendingSeeks.set(player, time);
    player.preload = 'metadata';
    if (player.networkState !== HTMLMediaElement.NETWORK_LOADING) player.load();
  }

  function syncView(time, play) {
    const file = compact.matches ? 'long-sequence-synced-mobile' : 'long-sequence-synced';
    if (file !== comparisonFile) {
      comparison.width = compact.matches ? 960 : 1920;
      comparison.height = compact.matches ? 792 : 396;
      comparison.poster = `assets/videos/${file}.jpg`;
      comparison.src = `assets/videos/${file}.mp4`;
      comparisonFile = file;
    }
    comparison.currentTime = time;
    renderPrompt(time * speed);
    if (play) comparison.play().catch(() => {});
  }

  longButton.addEventListener('click', () => {
    if (longComparison.hidden) {
      const reference = activePlayer;
      const time = reference.ended ? 0 : (pendingSeeks.get(reference) ?? reference.currentTime);
      for (const player of longPlayers) player.pause();
      longStreams.hidden = true;
      longComparison.hidden = false;
      activePlayer = comparison;
      longButton.textContent = 'Show individual players';
      syncView(time / speed, true);
      return;
    }
    const time = comparison.currentTime * speed;
    comparison.pause();
    longComparison.hidden = true;
    longStreams.hidden = false;
    activePlayer = longPlayers[0];
    for (const player of longPlayers) seekIndividual(player, time);
    renderPrompt(time);
    longButton.textContent = 'Play together';
  });
  compact.addEventListener('change', () => {
    if (!longComparison.hidden) syncView(comparison.currentTime, !comparison.paused);
  });
  for (const player of longPlayers) {
    player.defaultPlaybackRate = speed;
    player.playbackRate = speed;
    player.addEventListener('loadedmetadata', () => {
      const time = pendingSeeks.get(player);
      if (time === undefined) return;
      player.currentTime = time;
      pendingSeeks.delete(player);
    });
  }
  longControls.hidden = false;
}

document.addEventListener('play', (event) => {
  if (!(event.target instanceof HTMLVideoElement)) return;
  const playingLongSequence = longStreams?.contains(event.target);
  for (const player of document.querySelectorAll('video')) {
    if (playingLongSequence && longStreams.contains(player)) continue;
    if (player !== event.target && !player.paused) player.pause();
  }
}, true);

loadExamples();
