import { useState } from 'react'
import { scaleSequential } from 'd3-scale'
import { interpolateBlues } from 'd3-scale-chromatic'
import { api, IOI } from '../api'
import { Card, ErrorNote, Field, RunButton, Select, TextInput, Note } from '../components/ui'
import Anatomy from '../components/Anatomy'

function HeadGrid({ pattern, tokens, size = 130 }) {
  const n = tokens.length
  const cell = size / n
  const color = scaleSequential(interpolateBlues).domain([0, 1])
  return (
    <svg width={size} height={size}>
      {pattern.map((row, q) =>
        row.map((v, k) => (
          <rect key={`${q}-${k}`} x={k * cell} y={q * cell} width={cell} height={cell} fill={color(v)}>
            <title>{`${tokens[q]} → ${tokens[k]} : ${v.toFixed(3)}`}</title>
          </rect>
        )),
      )}
    </svg>
  )
}

export default function AttentionPanel() {
  const [prompt, setPrompt] = useState(IOI.clean)
  const [layer, setLayer] = useState('9')
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const run = async () => {
    setBusy(true); setError(null)
    try { setData(await api('attention', { prompt, layer: Number(layer) })) }
    catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  return (
    <div className="flex flex-col gap-4">
      <Note>
        Attention is <b>not</b> explanation. A head can look straight at a word and do
        nothing with it. Use this to form hypotheses, then test them with patching.
      </Note>
      <details className="group rounded-lg border border-[var(--line)] bg-[var(--surface)]">
        <summary className="cursor-pointer list-none px-4 py-2.5 text-[13px] text-[var(--text-dim)] hover:text-[var(--text)]">
          <span className="text-[var(--accent)]">Where this happens</span> — Attention patterns come from inside the heads below — before their output reaches the shared stream.
        </summary>
        <div className="border-t border-[var(--line-soft)] p-5">
          <Anatomy active="attn" compact />
        </div>
      </details>
      <div className="flex items-end gap-3">
        <Field label="prompt" className="flex-1">
          <TextInput value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </Field>
        <Field label="layer">
          <Select value={layer} onChange={(e) => setLayer(e.target.value)}
            options={Array.from({ length: 12 }, (_, i) => String(i))} />
        </Field>
        <RunButton busy={busy} onClick={run} />
      </div>
      <ErrorNote error={error} />
      {data && (
        <Card title={`layer ${data.layer} — all ${data.n_heads} heads`}>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
            {data.patterns[0].map((pattern, h) => (
              <div key={h} className="flex flex-col items-center gap-1">
                <HeadGrid pattern={pattern} tokens={data.tokens} />
                <span className="mono text-xs text-[var(--text-mute)]">L{data.layer}H{h}</span>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  )
}
