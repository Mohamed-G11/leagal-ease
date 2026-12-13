/** API address: set at run time (/config.js), else at build time, else the local API. */
export const API_URL =
  window.__LEGALEASE_CONFIG__?.apiUrl || import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api/v1';
