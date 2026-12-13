#!/bin/sh
# Point the built web app at this environment's API.
if [ -n "$API_URL" ]; then
    printf 'window.__LEGALEASE_CONFIG__ = { apiUrl: "%s" };\n' "$API_URL" > /usr/share/nginx/html/config.js
fi
