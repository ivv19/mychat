/* MyChat service worker: privacy-first shell caching. */
const SHELL_CACHE = 'mychat-shell-v7';
const SHELL_ASSETS = [
  '/',
  '/app.js',
  '/appearance.js',
  '/voice.js',
  '/voice-recorder.js',
  '/styles.css',
  '/manifest.webmanifest',
  '/icon.svg',
  '/symbols.svg',
  '/portraits.png',
  '/dream-room.png',
  '/rain-window.png',
];
const API_PREFIXES = ['/v1/', '/health/'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then((cache) => cache.addAll(SHELL_ASSETS)),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((names) =>
        Promise.all(
          names
            .filter((name) => name.startsWith('mychat-shell-') && name !== SHELL_CACHE)
            .map((name) => caches.delete(name)),
        ),
      )
      .then(() => self.clients.claim()),
  );
});

self.addEventListener('fetch', (event) => {
  const request = event.request;
  const url = new URL(request.url);
  // API and authenticated traffic is always network-only and never enters
  // Cache Storage. Cookie-bearing requests cannot be inspected from a service
  // worker, so every /v1/ and /health/ request, every non-GET request, and
  // every Authorization-bearing request bypasses the cache unconditionally.
  const isNetworkOnly =
    request.method !== 'GET' ||
    request.headers.has('Authorization') ||
    API_PREFIXES.some((prefix) => url.pathname.startsWith(prefix));

  if (isNetworkOnly) {
    event.respondWith(fetch(request));
    return;
  }

  if (request.mode === 'navigate') {
    event.respondWith(
      fetch(request).catch(() =>
        caches.open(SHELL_CACHE).then((cache) =>
          cache.match('/').then((cached) => {
            if (!cached) {
              return Response.error();
            }
            return new Response(cached.body, {
              status: cached.status,
              headers: {
                'X-MyChat-Offline': '1',
                'Content-Type': 'text/html; charset=utf-8',
              },
            });
          }),
        ),
      ),
    );
    return;
  }

  if (SHELL_ASSETS.includes(url.pathname)) {
    event.respondWith(
      fetch(request)
        .then(async (response) => {
          if (response.ok) {
            const cache = await caches.open(SHELL_CACHE);
            await cache.put(request, response.clone());
          }
          return response;
        })
        .catch(() =>
          caches.open(SHELL_CACHE).then((cache) => cache.match(request)),
        ),
    );
    return;
  }

  event.respondWith(fetch(request));
});
