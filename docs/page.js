(() => {
  const get = id => document.getElementById(id);
  const teaser = get('teaser-video');
  if (teaser && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const visible = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        visible.disconnect();
        teaser.play().catch(() => {});
      }
    }, {threshold: .35});
    visible.observe(teaser);
  }
  const picker = get('case-picker');
  const levels = get('levels');
  const views = get('views');
  const wipe = get('wipe');
  let subject = queryCases[0];
  let region = subject.regions[0];
  let camera = region.views[0];

  function choice(label, image, handler) {
    const button = document.createElement('button');
    button.type = 'button';
    if (image) {
      const thumb = document.createElement('img');
      thumb.alt = '';
      thumb.src = image;
      button.append(thumb);
    }
    const caption = document.createElement('span');
    caption.textContent = label;
    button.append(caption);
    button.addEventListener('click', handler);
    return button;
  }
  function mark(container, index) {
    [...container.children].forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
  }
  function displayFrame() {
    get('rgb').src = camera.prefix + '-rgb.webp';
    get('segment').src = camera.prefix + '-overlay.webp';
    get('mask-link').href = camera.prefix + '-mask.png';
    get('rgb').alt = subject.name + ' photographed from camera ' + camera.frame;
    get('segment').alt = region.name + ' predicted from camera ' + camera.frame;
    get('level-tag').textContent = region.name;
    get('case-note').textContent = camera.frame === region.ref
      ? 'Camera ' + camera.frame + ' is the reference view used to define this query.'
      : 'Camera ' + camera.frame + ' is a target view. The query was defined in camera ' + region.ref + '.';
    mark(views, region.views.indexOf(camera));
  }
  function displayRegion(previous) {
    camera = region.views.find(v => v.frame === previous) || region.views[0];
    views.replaceChildren(...region.views.map(view => choice(view.frame.replace('IMG_', ''), view.prefix + '-rgb.webp', () => {
      camera = view;
      displayFrame();
    })));
    mark(levels, subject.regions.indexOf(region));
    get('level-copy').textContent = region.note;
    displayFrame();
  }
  function displayCase() {
    region = subject.regions[0];
    get('case-source').textContent = subject.source;
    get('case-name').textContent = subject.name;
    get('selection-field').hidden = subject.regions.length < 2;
    levels.replaceChildren(...subject.regions.map(item => choice(item.name, null, () => {
      region = item;
      displayRegion(camera.frame);
    })));
    mark(picker, queryCases.indexOf(subject));
    displayRegion();
  }
  picker.replaceChildren(...queryCases.map(item => choice(item.name, item.regions[0].views[0].prefix + '-rgb.webp', () => {
    subject = item;
    displayCase();
  })));
  displayCase();
  wipe.addEventListener('input', () => {
    get('compare').style.setProperty('--split', wipe.value + '%');
    wipe.setAttribute('aria-valuetext', wipe.value + ' percent RGB');
  });
  const link = document.querySelector('#figure-link');
  const dialog = document.querySelector('#diagram-dialog');
  link.addEventListener('click', event => {
    if (typeof dialog.showModal !== 'function') return;
    event.preventDefault();
    dialog.showModal();
  });
  document.querySelector('#close-figure').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  const code = document.querySelector('#bib');
  const copy = document.querySelector('#copy');
  const status = document.querySelector('#copy-status');
  const original = copy.innerHTML;
  let reset;
  copy.addEventListener('click', async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(code.textContent);
      copy.textContent = 'Copied';
      status.textContent = 'BibTeX copied to clipboard.';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      copy.textContent = 'Text selected';
      status.textContent = 'Use your keyboard’s copy command to copy the selected BibTeX.';
    }
    reset = setTimeout(() => { copy.innerHTML = original; status.textContent = ''; }, 2500);
  });
})();
