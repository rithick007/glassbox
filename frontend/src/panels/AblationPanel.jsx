import { useState } from 'react'
import { api, IOI } from '../api'
import { Bars, Card, ErrorNote, Explainer, Field, RunButton, Select, TextInput } from '../components/ui'
import Anatomy from '../components/Anatomy'
import { CircuitChips } from '../circuit'
import { useCircuit } from '../circuitContext'

export default function AblationPanel() {
  const [prompt, setPrompt] = useState(IOI.clean)
  const [mode, setMode] = useState('mean')
  const [correct, setCorrect] = useState(IOI.correct)
  const [wrong, setWrong] = useState(IOI.wrong)
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const { heads } = useCircuit()

  const run = async () => {
    setBusy(true); setError(null)
    try {
      setData(await api('ablation', { prompt, heads, mode, correct: correct || null, wrong: wrong || null }))
    } catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  const drop = data && data.logit_diff_before != null
    ? data.logit_diff_before - data.logit_diff_after : null

  return (
    <div className="flex flex-col gap-4">
      <Explainer>
        The lesion study: remove the circuit's heads outright (zero, or their mean
        output to stay on-distribution) and watch the prediction change. On IOI you'll
        also meet <em>self-repair</em> — knock out the name movers and backup heads
        partially take over, which is exactly why the Faithfulness panel measures
        instead of assuming.
      </Explainer>
      <details className="group rounded-lg border border-[var(--line)] bg-[var(--surface)]">
        <summary className="cursor-pointer list-none px-4 py-2.5 text-[13px] text-[var(--text-dim)] hover:text-[var(--text)]">
          <span className="text-[var(--accent)]">Where this happens</span> — Ablation removes a component’s contribution from the shared stream, so nothing downstream can read it.
        </summary>
        <div className="border-t border-[var(--line-soft)] p-5">
          <Anatomy active="attn" compact />
        </div>
      </details>
      <div className="flex items-end gap-3">
        <Field label="prompt" className="flex-1"><TextInput value={prompt} onChange={(e) => setPrompt(e.target.value)} /></Field>
        <Field label="mode"><Select value={mode} onChange={(e) => setMode(e.target.value)} options={['mean', 'zero']} /></Field>
        <Field label="correct"><TextInput value={correct} onChange={(e) => setCorrect(e.target.value)} /></Field>
        <Field label="wrong"><TextInput value={wrong} onChange={(e) => setWrong(e.target.value)} /></Field>
        <RunButton busy={busy} onClick={run} disabled={busy || heads.length === 0} />
      </div>
      <CircuitChips />
      <ErrorNote error={error} />
      {data && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <Card title="before ablation">
            <Bars items={data.baseline_top.map((d) => ({ label: d.token, value: d.prob }))} />
          </Card>
          <Card title={`after ablating ${data.components.length} head(s) — ${data.mode}`}>
            <Bars items={data.ablated_top.map((d) => ({ label: d.token, value: d.prob }))} />
          </Card>
          {drop != null && (
            <Card title="behaviour metric" className="lg:col-span-2">
              <p className="text-sm text-[var(--text-dim)]">
                logit diff <span className="mono">{data.logit_diff_before.toFixed(2)}</span> →{' '}
                <span className="mono">{data.logit_diff_after.toFixed(2)}</span>{' '}
                <span className={drop > 0 ? 'text-rose-400' : 'text-emerald-400'}>
                  ({drop > 0 ? '−' : '+'}{Math.abs(drop).toFixed(2)} {drop > 0 ? 'lost' : 'gained'})
                </span>
              </p>
            </Card>
          )}
        </div>
      )}
    </div>
  )
}
