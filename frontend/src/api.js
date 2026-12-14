// Thin client for the Glass Box backend. Every call is a POST with JSON
// (except health); errors surface the FastAPI `detail` message so panels can
// show something actionable instead of "500".

export async function api(path, body) {
  const res = await fetch(`/api/${path}`, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const data = await res.json()
      if (data.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    } catch { /* keep the status text */ }
    throw new Error(detail)
  }
  return res.json()
}

// The canonical IOI example — the same pair every demo and the literature use.
// Panels prefill with it so first-time users see a real result in one click.
export const IOI = {
  clean: 'When Mary and John went to the store, John gave a drink to',
  corrupt: 'When John and Mary went to the store, Mary gave a drink to',
  correct: ' Mary',
  wrong: ' John',
}
