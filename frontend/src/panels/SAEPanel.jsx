import { useState } from 'react'
import { api } from '../api'
import { Card, ErrorNote, Explainer, Field, RunButton, Select, TextInput } from '../components/ui'

export default function SAEPanel({ onPickFeature }) {
  const [prompt, setPrompt] = useState('The Golden Gate Bridge stretches across the bay in San Francisco')
  const [layer, setLayer] = useState('8')
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const run = async () => {
    setBusy(true); setError(null)
    try { setData(await api('sae', { prompt, layer: Number(layer), top_k: 12, fetch_labels: true })) }
    catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  const maxAct = data ? Math.max(...data.features.map((f) => f.activation), 1e-9) : 1

  return (
    <div className="flex flex-col gap-4">
      <Explainer>
        Single neurons mean many things at once; sparse-autoencoder features mostly mean
        <em> one</em>. This panel re-expresses the residual stream at the last token as
        the handful of human-readable concepts currently active (labels from
        Neuronpedia; first call per layer downloads the SAE, ~30s). Send a feature to
        the Steering panel to prove it's causal, not just a label.
      </Explainer>
      <div className="flex items-end gap-3">
        <Field label="prompt" className="flex-1"><TextInput value={prompt} onChange={(e) => setPrompt(e.target.value)} /></Field>
        <Field label="layer"><Select value={layer} onChange={(e) => setLayer(e.target.value)} options={Array.from({ length: 12 }, (_, i) => String(i))} /></Field>
        <RunButton busy={busy} onClick={run} />
      </div>
      <ErrorNote error={error} />
      {data && (
        <Card title={`concepts active at layer ${data.layer}, token ${JSON.stringify(data.token)}`}>
          <div className="flex flex-col gap-1.5">
            {data.features.map((f) => (
              <div key={f.index} className="flex items-center gap-2 text-sm">
                <a href={f.neuronpedia_url} target="_blank" rel="noreferrer"
                  className="mono w-16 shrink-0 text-[var(--accent)] hover:underline">#{f.index}</a>
                <div className="h-4 w-32 shrink-0 rounded bg-[var(--surface-2)]">
                  <div className="h-4 rounded bg-violet-500" style={{ width: `${(f.activation / maxAct) * 100}%` }} />
                </div>
                <span className="flex-1 truncate text-[var(--text-dim)]">{f.label ?? <span className="text-[var(--text-mute)]">no label fetched</span>}</span>
                {onPickFeature && (
                  <button onClick={() => onPickFeature(data.layer, f.index)}
                    className="shrink-0 text-xs text-[var(--accent)] underline hover:text-[var(--accent)]">steer →</button>
                )}
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}
