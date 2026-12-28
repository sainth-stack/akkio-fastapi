/**
 * Storage prefix for this app. It must be the same on every page: the URL path changes
 * with each route, so using it directly would hide records saved from another page.
 */
export function appStorageScope(): string {
  if (typeof window === 'undefined') return 'app';
  const base = (window as { __AKKIO_BASE_PATH__?: string }).__AKKIO_BASE_PATH__;
  if (base) return base.replace(/\/$/, '');
  return window.location.pathname.match(/^\/app\/[^/]+/)?.[0] || 'app';
}
