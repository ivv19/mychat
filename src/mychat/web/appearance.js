'use strict';

// Only the active local images live in IndexedDB. Replacing or resetting a
// slot discards its previous file. No image bytes enter a request or cookie.
function initAppearance(light) {
  const dialog = document.getElementById('appearance-dialog');
  const status = document.getElementById('appearance-status');
  const alpha = document.getElementById('glass-alpha');
  const blur = document.getElementById('room-blur');
  const portraits = { left: '银发', right: '棕发', star: '星星' };
  const slots = {
    companion: ['助手头像', portraits, 'left'],
    self: ['我的头像', portraits, 'right'],
    room: ['聊天背景', { room: '晨光', rain: '雨窗' }, 'room'],
  };
  const defaults = { companion: 'left', self: 'right', room: 'room', dark: false, alpha: 68, blur: 0 };
  const prefs = { ...defaults };
  const legacy = document.cookie.match(/(?:^|; *)mychat_appearance=(room|rain)-(true|false)-(\d{2})-(\d{1,2})(?:;|$)/);
  if (legacy) Object.assign(prefs, { room: legacy[1], dark: legacy[2] === 'true', alpha: +legacy[3], blur: +legacy[4] });
  const urls = {};
  const groups = {};
  const edits = {};
  let db;
  const pending = new Set();

  function render() {
    document.body.classList.toggle('night', prefs.dark);
    light.setAttribute('aria-pressed', String(prefs.dark));
    alpha.value = prefs.alpha;
    blur.value = prefs.blur;
    document.body.style.setProperty('--bubble', String(alpha.value / 100));
    document.body.style.setProperty('--blur', blur.value + 'px');
    document.getElementById('glass-value').value = alpha.value + '%';
    document.getElementById('blur-value').value = blur.value + ' px';
    for (const [key, [, choices, fallback]] of Object.entries(slots)) {
      const value = prefs[key];
      const file = value instanceof Blob;
      const selected = file ? 'custom' : Object.hasOwn(choices, value) ? value : fallback;
      if (urls[key]?.blob !== value) {
        if (urls[key]) URL.revokeObjectURL(urls[key].url);
        urls[key] = file ? { url: URL.createObjectURL(value), blob: value } : null;
      }
      const image = file ? 'url("' + urls[key].url + '")' : '';
      if (key === 'room') {
        document.body.classList.toggle('rain', selected === 'rain');
        document.body.classList.toggle('custom-room', file);
        document.body.style.setProperty('--custom-room', image);
      } else {
        const preset = selected === 'star' ? '#fdf6fd url("/icon.svg") center / cover' :
          'url("/portraits.png") ' + selected + ' center / 200% 100%';
        document.body.style.setProperty('--' + key + '-avatar', file ? image + ' center / cover' : preset);
      }
      for (const button of groups[key].querySelectorAll('button')) {
        button.setAttribute('aria-pressed', String(selected === button.dataset.value));
        if (button.dataset.value === 'custom') {
          button.style.backgroundImage = image;
          button.firstChild.hidden = file;
        }
      }
    }
  }

  function unavailable() {
    status.textContent = '浏览器未能保存外观。当前页面仍可使用。';
  }

  function save(...keys) {
    for (const key of keys) pending.add(key);
    render();
    if (!db || !pending.size) return;
    try {
      const transaction = db.transaction('settings', 'readwrite');
      transaction.onabort = unavailable;
      const store = transaction.objectStore('settings');
      for (const key of pending) store.put(prefs[key], key);
      pending.clear();
    } catch {
      unavailable();
    }
  }

  async function chooseImage(key, file) {
    const revision = ++edits[key];
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > 10 * 1024 * 1024) {
      status.textContent = '请选择 10 MB 以内的 JPG、PNG 或 WebP 图片。';
      return;
    }
    try {
      const bitmap = await createImageBitmap(file);
      bitmap.close();
      if (revision !== edits[key]) return;
      prefs[key] = file.slice(0, file.size, file.type);
      status.textContent = '自选图片仅保存在当前浏览器。';
      save(key);
    } catch {
      if (revision === edits[key]) status.textContent = '图片无法读取，请换一张。';
    }
  }

  for (const [key, [title, choices]] of Object.entries(slots)) {
    const background = key === 'room';
    edits[key] = 0;
    const host = document.getElementById(background ? 'background-choices' : 'avatar-choices');
    const group = groups[key] = el('div', { class: 'picture-choices', role: 'group', 'aria-label': title });
    const input = el('input', { type: 'file', hidden: '', accept: 'image/jpeg,image/png,image/webp', 'aria-label': '选择' + title });
    input.addEventListener('change', () => {
      const file = input.files[0];
      input.value = '';
      if (file) chooseImage(key, file);
    });
    for (const [value, name] of Object.entries({ ...choices, custom: '自选图片' })) {
      const button = el('button', {
        type: 'button', title: name, 'aria-label': title + ' · ' + name, 'data-value': value,
        click: function () {
          if (value === 'custom') return input.click();
          edits[key]++;
          prefs[key] = value;
          status.textContent = '自选图片仅保存在当前浏览器。';
          save(key);
        },
      });
      if (value === 'custom') button.appendChild(document.querySelector('#chat-attach .i').cloneNode(true));
      if (background) button.appendChild(el('span', { text: name }));
      group.appendChild(button);
    }
    host.appendChild(el('div', { class: 'picture-row' }, [el('h3', { text: title }), group, input]));
  }

  for (const id of ['appearance-open', 'appearance-settings']) {
    document.getElementById(id).addEventListener('click', () => {
      if (typeof chatVoice !== 'undefined') chatVoice.exit();
      dialog.showModal();
    });
  }
  for (const id of ['appearance-close', 'appearance-done']) {
    document.getElementById(id).addEventListener('click', () => dialog.close());
  }
  document.getElementById('appearance-reset').addEventListener('click', () => {
    for (const key of Object.keys(edits)) edits[key]++;
    Object.assign(prefs, defaults);
    status.textContent = '已恢复默认外观。';
    save(...Object.keys(defaults));
  });
  light.addEventListener('click', () => {
    prefs.dark = !prefs.dark;
    save('dark');
  });
  for (const control of [alpha, blur]) {
    control.addEventListener('input', () => {
      prefs.alpha = +alpha.value;
      prefs.blur = +blur.value;
      save(control === alpha ? 'alpha' : 'blur');
    });
  }
  render();
  try {
    const open = indexedDB.open('mychat-appearance', 2);
    open.onupgradeneeded = event => {
      if (event.oldVersion === 0) {
        open.result.createObjectStore('settings');
        return;
      }
      const store = open.transaction.objectStore('settings');
      const prior = store.get('appearance');
      prior.onsuccess = () => {
        for (const [key, value] of Object.entries(prior.result || {})) store.put(value, key);
        store.delete('appearance');
      };
    };
    open.onblocked = unavailable;
    open.onerror = unavailable;
    open.onsuccess = () => {
      const connection = open.result;
      connection.onversionchange = () => connection.close();
      const transaction = connection.transaction('settings');
      transaction.onabort = unavailable;
      const persisted = {};
      for (const key of Object.keys(defaults)) {
        const read = transaction.objectStore('settings').get(key);
        read.onsuccess = () => {
          if (read.result !== undefined) persisted[key] = read.result;
        };
      }
      transaction.oncomplete = () => {
        db = connection;
        for (const [key, value] of Object.entries(persisted)) {
          if (!pending.has(key)) prefs[key] = value;
        }
        save();
      };
    };
  } catch {
    unavailable();
  }
}
