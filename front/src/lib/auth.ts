// frontend/src/lib/auth.ts
// CF Access authentication helpers. The JWT is carried by the browser in the
// CF_Authorization cookie (set by Cloudflare Access); we only read it to
// forward it as the CF-Access-JWT-Assertion header for the dev-bypass path.
// The token value is never logged or persisted.

const CF_COOKIE_NAME = 'CF_Authorization';

/** Reads the CF Access JWT from the browser cookie jar. Empty when absent. */
export function getAuthToken(): string {
  if (typeof document === 'undefined') return '';
  const match = document.cookie
    .split('; ')
    .find((row) => row.startsWith(`${CF_COOKIE_NAME}=`));
  return match ? decodeURIComponent(match.slice(CF_COOKIE_NAME.length + 1)) : '';
}

/** Builds the auth headers for API calls. Empty object when unauthenticated
 * (mock / dev-bypass mode). */
export function buildAuthHeaders(): Record<string, string> {
  const token = getAuthToken();
  return token ? { 'CF-Access-JWT-Assertion': token } : {};
}

/** Redirects the browser to the Cloudflare Access login page, returning to
 * the current path after successful login. */
export function redirectToCfLogin(): void {
  const domain = import.meta.env.VITE_CF_TEAM_DOMAIN;
  if (!domain) return; // dev mode without CF Access — no redirect target
  window.location.href =
    `https://${domain}/cdn-cgi/access/login${window.location.pathname}`;
}
