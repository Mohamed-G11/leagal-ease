/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_URL?: string;
}

interface Window {
  /** Written by /config.js when the container starts. */
  readonly __LEGALEASE_CONFIG__?: { apiUrl?: string };
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
