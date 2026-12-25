// Run from the checkout with Node and Playwright. This starts its own demo
// instance and refuses to use an occupied port or another running app.
'use strict';
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const path = require('node:path');
const fs = require('node:fs');
const os = require('node:os');
const {once} = require('node:events');
const { setTimeout: wait } = require('node:timers/promises');
const { chromium } = require('playwright');

const root = path.resolve(__dirname, '../..');
const python = process.env.PYTHON || path.resolve(root, process.platform === 'win32'
  ? '.venv/Scripts/python.exe' : '.venv/bin/python');
const errors = [];

async function startDemo() {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'mychat-portfolio-ui-'));
  const child = spawn(python, ['-B', '-c', [
    'import asyncio, sys, uvicorn, socket, threading',
    'from pathlib import Path',
    'sys.path.insert(0, "scripts")',
    'from demo_portfolio import demo_app',
    'with socket.socket() as sock:',
    '    sock.bind(("127.0.0.1", 0))',
    '    app = asyncio.run(demo_app(Path(sys.argv[1]) / "demo.db", sample=True))',
    '    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))',
    '    def finish():',
    '        sys.stdin.readline()',
    '        server.should_exit = True',
    '    threading.Thread(target=finish, daemon=True).start()',
    '    print(sock.getsockname()[1], flush=True)',
    '    server.run(sockets=[sock])',
  ].join('\n'), temp], { cwd: root, windowsHide: true, stdio: ['pipe', 'pipe', 'inherit'] });
  const guard = setTimeout(() => child.kill(), 90000);
  async function stop() {
    clearTimeout(guard);
    if (child.pid && child.exitCode === null && child.signalCode === null) {
      const done = once(child, 'exit');
      child.stdin.end('\n');
      const timeout = setTimeout(() => child.kill(), 5000);
      await done;
      clearTimeout(timeout);
    }
    fs.rmSync(temp, {recursive: true, force: true, maxRetries: 3});
  }
  try {
    const port = await new Promise((resolve, reject) => {
      child.once('error', reject);
      child.once('exit', () => reject(new Error('Demo exited before binding a port')));
      child.stdout.once('data', chunk => resolve(Number(chunk.toString().trim())));
    });
    const url = 'http://127.0.0.1:' + port;
    for (let i = 0; i < 60; i++) {
      if (await fetch(url + '/health/live').then(r => r.ok).catch(() => false)) {
        return { url, stop };
      }
      await wait(100);
    }
    throw new Error('Demo did not start');
  } catch (error) {
    await stop();
    throw error;
  }
}

async function waitForAppearance(page, key, expected) {
  await page.waitForFunction(([key, expected]) => new Promise(resolve => {
    const open = indexedDB.open('mychat-appearance', 2);
    open.onerror = () => resolve(false);
    open.onsuccess = () => {
      const db = open.result;
      if (!db.objectStoreNames.contains('settings')) {
        db.close();
        resolve(false);
        return;
      }
      const read = db.transaction('settings').objectStore('settings').get(key);
      read.onerror = () => {
        db.close();
        resolve(false);
      };
      read.onsuccess = () => {
        db.close();
        resolve(expected === 'image' ? read.result instanceof Blob : read.result === expected);
      };
    };
  }), [key, expected]);
}

async function run(browser, url) {
  async function open(width, height) {
    const page = await browser.newPage({
      viewport: {width, height}, isMobile: width < 600, hasTouch: width < 600,
      locale: 'zh-CN', timezoneId: 'Asia/Shanghai', reducedMotion: 'reduce',
    });
    page.on('pageerror', error => errors.push(error.message));
    page.setDefaultTimeout(8000);
    const expired = '00000000-0000-4000-8000-000000000001';
    const demoCookie = 'mychat_demo_' + new URL(url).port;
    await page.context().addCookies([
      {name: 'mychat_conversation', value: 'personal', url},
      {name: demoCookie, value: expired, url},
    ]);
    await page.goto(url);
    await page.locator('.turn-context').first().waitFor();
    const cookies = await page.context().cookies(url);
    assert.equal(cookies.find(c => c.name === 'mychat_conversation').value, 'personal');
    assert(!cookies.some(c => c.name === demoCookie));
    return page;
  }

  for (const [width, height] of [[320, 660], [390, 844], [1360, 850]]) {
    const page = await open(width, height);
    await page.click('#appearance-open');
    const outside = await page.evaluate(() =>
      [...document.querySelectorAll('.app-actions, #appearance-open, #chat-lookup, #chat-send, #appearance-dialog, .picture-choices button')]
        .filter(el => {
          const r = el.getBoundingClientRect();
          return !r.width || r.left < 0 || r.right > innerWidth || r.top < 0 || r.bottom > innerHeight;
        }).map(el => el.id || el.title));
    assert.deepEqual(outside, []);
    await page.locator('[data-value=star]').first().click();
    await page.locator('[data-value=left]').last().click();
    await page.click('[data-value=rain]');
    await page.locator('#room-blur').press('ArrowRight');
    await page.click('#appearance-done');
    await page.click('#light-toggle');
    await waitForAppearance(page, 'dark', true);
    await page.reload();
    await page.locator('body.night.rain').waitFor();
    assert.equal(await page.locator('#room-blur').inputValue(), '1');
    await page.click('#settings-toggle');
    await page.click('#appearance-settings');
    assert.deepEqual(await page.locator('.picture-choices [aria-pressed=true]').evaluateAll(
      els => els.map(el => el.dataset.value)), ['star', 'left', 'rain']);
    const input = page.locator('#background-choices input');
    await input.setInputFiles({name: 'bad.png', mimeType: 'image/png', buffer: Buffer.from('invalid')});
    await page.getByText('图片无法读取，请换一张。').waitFor();
    assert(await page.locator('body.rain').count());
    await input.setInputFiles(path.resolve(root, 'src/mychat/web/dream-room.png'));
    await page.locator('body.custom-room').waitFor();
    await waitForAppearance(page, 'room', 'image');
    await page.reload();
    await page.locator('body.custom-room').waitFor();
    assert.match(await page.evaluate(() => getComputedStyle(document.body, '::before').backgroundImage), /blob:/);
    await page.click('#appearance-open');
    await page.click('#appearance-reset');
    await page.click('#appearance-close');
    await waitForAppearance(page, 'room', 'room');
    await page.reload();
    await page.locator('.turn-context').first().waitFor();
    assert.equal(await page.locator('body.custom-room, body.night, body.rain').count(), 0);
    await page.click('#chat-lookup');
    await page.click('.memory-timeline summary');
    assert.match(await page.locator('.memory-timeline').innerText(), /记录时间[\s\S]*最近带入[\s\S]*Asia\/Shanghai/);
    await page.getByRole('button', {name: '查看原话'}).click();
    await page.getByText('我喜欢在下雨天听钢琴曲。', {exact: true}).waitFor();
    await page.keyboard.press('Escape');
    assert.equal(await page.evaluate(() => document.activeElement.textContent), '查看原话');
    await page.close();
    console.log(width, 'appearance, persistence, timestamp and origin passed');
  }

  const page = await open(390, 844);
  const send = async () => {
    await page.click('#chat-new');
    await page.fill('#chat-message', '窗外又下雨了，有点想家。');
    await page.click('#chat-send');
    await page.click('.turn-context summary');
    return page.locator('#chat-log').innerText();
  };
  await page.locator('.turn-context summary').first().click();
  await page.click('.revise-inline');
  await page.getByLabel('修订内容').fill('用户喜欢在下雨天听小提琴曲');
  await page.click('button[value=save]');
  await page.locator('#mem-list .proposed').waitFor();
  await page.click('#settings-close');
  assert.doesNotMatch(await send(), /小提琴曲|钢琴曲/);
  await page.click('.trace-footer button');
  await page.getByRole('button', { name: '确认', exact: true }).click();
  await page.locator('#mem-list .warm').waitFor();
  await page.click('#settings-close');
  assert.match(await send(), /小提琴曲[\s\S]*修订版本[\s\S]*关键词匹配/);
  await page.reload();
  await page.click('.turn-context summary');
  assert.match(await page.locator('.turn-context').innerText(), /带入前为温记忆/);
  await page.click('.chat-options summary');
  await page.check('#memory-silent');
  assert.match(await send(), /记忆已暂停/);
  assert.equal(await page.locator('.turn-context li').count(), 0);
  await page.click('#silent-indicator');
  for (let i = 0; i < 31; i++) {
    const create = await page.request.post(url + '/v1/memories', {data: {kind: 'fact', content: '合成条目 ' + i}});
    assert.equal(create.status(), 201);
  }
  await page.click('#chat-lookup');
  await page.locator('#mem-next').waitFor();
  assert.equal(await page.locator('#mem-list article').count(), 30);
  await page.click('#mem-next');
  await page.locator('#mem-page').getByText('2 / 2').waitFor();
  assert.equal(await page.locator('#mem-list article').count(), 3);
  await page.click('#mem-previous');
  await page.locator('#mem-page').getByText('1 / 2').waitFor();
  await page.fill('#mem-query', '小提琴曲');
  await page.locator('#mem-count').getByText('1 条').waitFor();
  await page.click('button[data-heat=hot]');
  await page.locator('button[data-heat=hot][aria-pressed=true]').waitFor();
  assert.match(await page.locator('.memory-timeline').innerText(), /带入 1 次/);
  page.once('dialog', d => d.accept());
  await page.getByRole('button', {name: '删除', exact: true}).click();
  await page.locator('#mem-count').getByText('0 条').waitFor();
  await page.click('#settings-close');
  assert.doesNotMatch(await send(), /小提琴曲|钢琴曲/);
  assert.deepEqual(errors, []);
  console.log('revision, history, silent mode, pagination, search, deletion passed');
}

(async () => {
  const {url, stop} = await startDemo();
  let browser;
  try {
    const edge = path.join(process.env['ProgramFiles(x86)'] || '', 'Microsoft/Edge/Application/msedge.exe');
    const executablePath = process.env.BROWSER_PATH || (process.platform === 'win32' && fs.existsSync(edge) ? edge : undefined);
    browser = await chromium.launch({ headless: true, executablePath });
    await run(browser, url);
  } finally {
    await stop();
    if (browser) await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
