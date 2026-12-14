import { useState } from 'react'
import { api, IOI } from '../api'
import { Bars, Card, ErrorNote, Explainer, Field, RunButton, TextInput } from '../components/ui'
import Anatomy from '../components/Anatomy'

export default function AttributionPanel() {
  const [prompt, setPrompt] = useState(IOI.clean)
  const [token, setToken] = useState('')
  const [withConcepts, setWithConcepts] = useState(false)
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const run = async () => {
    setBusy(true); setError(null)
    try {
      setData(await api('attribution', {
        prompt, token: token || null, top_k: 10,
        concept_layer: withConcepts ? 8 : null,
      }))
    } catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  return (
    <div className="flex flex-col gap-4">
      <Explainer>
        "Why did you say that?" — the predicted token's logit is (almost exactly) a sum
        of what each attention head and MLP wrote into the residual stream. Direct
        Logit Attribution splits that sum back up: positive bars pushed the token,
        negative bars pushed against it. On IOI the name movers top the list and the
        <em> negative</em> name movers (L10H7, L11H10) appear as suppressors.
      </Explainer>
      <details className="group rounded-lg border border-[var(--line)] bg-[var(--surface)]">
        <summary className="cursor-pointer list-none px-4 py-2.5 text-[13px] text-[var(--text-dim)] hover:text-[var(--text)]">
          <span className="text-[var(--accent)]">Where this happens</span> — Direct logit attribution splits the final score into exactly what each component contributed.
        </summary>
        <div className="border-t border-[var(--line-soft)] p-5">
          <Anatomy active="unembed" compact />
        </div>
      </details>
      <div className="flex items-end gap-3">
        <Field label="prompt" className="flex-1"><TextInput value={prompt} onChange={(e) => setPrompt(e.target.value)} /></Field>
        <Field label="token to explain (blank = model's top pick)">
          <TextInput value={token} onChange={(e) => setToken(e.target.value)} placeholder=" Mary" />
        </Field>
        <label className="flex items-center gap-1.5 pb-2 text-xs text-[var(--text-dim)]">
          <input type="checkbox" checked={withConcepts} onChange={(e) => setWithConcepts(e.target.checked)} className="accent-sky-500" />
          SAE concepts (slow first call)
        </label>
        <RunButton busy={busy} onClick={run} />
      </div>
      <ErrorNote error={error} />
      {data && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card title={`component contributions to ${JSON.stringify(data.predicted_token)} (p=${(data.predicted_prob * 100).toFixed(1)}%)`}>
            <Bars signed
              items={data.contributions.map((c) => ({ label: c.label, value: c.value }))}
              format={(v) => v.toFixed(2)} />
          </Card>
          {data.concepts.length > 0 && (
            <Card title="concepts active at the moment of decision (layer 8 SAE)">
              <ul className="list-inside list-disc text-sm text-[var(--text-dim)]">
                {data.concepts.map((c, i) => <li key={i}>{c}</li>)}
              </ul>
            </Card>
          )}
        </div>
      )}
    </div>
  )
}
