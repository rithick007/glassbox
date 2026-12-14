import { useState } from 'react'
import { api, IOI } from '../api'
import { Bars, Card, ErrorNote, Explainer, Field, RunButton, TextInput } from '../components/ui'

export default function PredictPanel() {
  const [prompt, setPrompt] = useState(IOI.clean)
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const run = async () => {
    setBusy(true); setError(null)
    try { setData(await api('predict', { prompt, top_k: 8 })) }
    catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  return (
    <div className="flex flex-col gap-4">
      <Explainer>
        The model reads the prompt as tokens and scores every word in its vocabulary as
        the possible next token. Everything else in Glass Box explains <em>why</em> these
        scores come out the way they do.
      </Explainer>
      <div className="flex items-end gap-3">
        <Field label="prompt" className="flex-1">
          <TextInput value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </Field>
        <RunButton busy={busy} onClick={run} />
      </div>
      <ErrorNote error={error} />
      {data && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card title="tokens as the model sees them">
            <div className="flex flex-wrap gap-1">
              {data.tokens.map((t, i) => (
                <span key={i} className="mono rounded bg-[var(--surface-2)] px-1.5 py-0.5 text-xs text-[var(--text-dim)]">{t}</span>
              ))}
            </div>
          </Card>
          <Card title="top next-token predictions">
            <Bars items={data.top.map((d) => ({ label: d.token, value: d.prob }))} />
          </Card>
        </div>
      )}
    </div>
  )
}
