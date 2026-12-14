import { useState } from 'react'
import { api } from '../api'
import { Card, ErrorNote, Explainer, Field, RunButton, TextInput } from '../components/ui'

// Feature #23031 in layer 8 is the famous "San Francisco" feature — the
// default gives a first-click "Golden Gate GPT-2" moment.
export default function SteeringPanel({ preset }) {
  const [prompt, setPrompt] = useState('I went for a walk and')
  const [layer, setLayer] = useState(String(preset?.layer ?? 8))
  const [feature, setFeature] = useState(String(preset?.feature ?? 23031))
  const [strength, setStrength] = useState('10')
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const run = async () => {
    setBusy(true); setError(null)
    try {
      setData(await api('steer', {
        prompt, layer: Number(layer), feature: Number(feature),
        strength: Number(strength), max_new_tokens: 40, temperature: 0.8,
      }))
    } catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  return (
    <div className="flex flex-col gap-4">
      <Explainer>
        The proof that SAE features are causal: add a feature's decoder direction into
        the residual stream at every position during generation and the model starts
        talking about that concept, unprompted. Small strengths nudge, large ones
        obsess, extreme ones break the text — the whole dose–response is part of the
        lesson. (This is the mechanism behind Anthropic's "Golden Gate Claude".)
      </Explainer>
      <div className="flex flex-wrap items-end gap-3">
        <Field label="prompt" className="min-w-64 flex-1"><TextInput value={prompt} onChange={(e) => setPrompt(e.target.value)} /></Field>
        <Field label="layer"><TextInput value={layer} onChange={(e) => setLayer(e.target.value)} style={{ width: 56 }} /></Field>
        <Field label="feature #"><TextInput value={feature} onChange={(e) => setFeature(e.target.value)} style={{ width: 90 }} /></Field>
        <Field label={`strength: ${strength}`}>
          <input type="range" min={0} max={30} step={1} value={strength} onChange={(e) => setStrength(e.target.value)} className="w-40 accent-sky-500" />
        </Field>
        <RunButton busy={busy} onClick={run}>Generate</RunButton>
      </div>
      <ErrorNote error={error} />
      {data && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card title="baseline (no steering)">
            <p className="text-sm leading-relaxed text-[var(--text-dim)]">{data.baseline_text}</p>
          </Card>
          <Card title={`steered — feature #${data.feature} @ layer ${data.layer}, strength ${data.strength}`}>
            <p className="text-sm leading-relaxed text-emerald-300">{data.steered_text}</p>
          </Card>
        </div>
      )}
    </div>
  )
}
