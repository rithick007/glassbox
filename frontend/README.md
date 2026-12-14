# Glass Box frontend

This React app calls the local FastAPI backend. Follow the [repository setup](../README.md#try-the-workbench) to start the API and install the frontend dependencies. Use Node.js 22.12 or later.

```bash
npm ci
npm run dev
```

Vite proxies browser requests under `/api` to `http://127.0.0.1:8000`. If port 8000 is occupied, start the backend on another local port and set the proxy target when starting Vite.

```bash
GLASSBOX_API_TARGET=http://127.0.0.1:8008 npm run dev
```

Run `npm run lint` and `npm run build` before pushing frontend changes. Use `npm run preview` to check the build locally. A hosted build needs a server that serves the frontend and routes the relative `/api` requests to FastAPI.

## Optional agent

From the repository root, install the API, agent, and any matching provider extra. For example, to use Google:

```bash
uv sync --locked --extra api --extra agent --extra agent-google
uv run --locked --extra api --extra agent --extra agent-google uvicorn glassbox.api.app:app --host 127.0.0.1 --port 8000
```

Set the provider key in the backend process environment, such as `GOOGLE_API_KEY`. Keep keys server-side and out of Git. Starting an agent run sends requests to the configured provider and can consume quota. See the [research notes](../RESEARCH.md) for how held-out circuit scores and the blind control are evaluated.
