// Base URL of the inference API (the Flask server in src/app.py).
// For local dev this is localhost; before deploying to Cloudflare Pages,
// point it at wherever the backend is hosted (Render, Fly.io, a VPS, or a
// Cloudflare Tunnel to your machine). Must be reachable over HTTPS when the
// frontend is served over HTTPS.
window.API_BASE = "http://127.0.0.1:5001";
