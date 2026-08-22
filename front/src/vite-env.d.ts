/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Backend base URL — mock SSE server (:3001) in dev, Fly.io in prod. */
  readonly VITE_API_URL?: string;
  /** Cloudflare Access team domain, e.g. myteam.cloudflareaccess.com */
  readonly VITE_CF_TEAM_DOMAIN?: string;
  /** Set to "1" to enable MSW REST mocks in the dev server. */
  readonly VITE_ENABLE_MSW?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
