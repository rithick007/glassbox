import { useState } from 'react'
import { api, IOI } from '../api'
import Heatmap from '../components/Heatmap'
import { Card, ErrorNote, Explainer, Field, Note, RunButton, Select, TextInput, Toolbar } from '../components/ui'
import Anatomy from '../components/Anatomy'
import { CircuitChips } from '../circuit'
import { useCircuit } from '../circuitContext'

export default function PatchingPanel() {
  const [form, setForm] = useState({ ...IOI })
  const [kind, setKind] = useState('eap')
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const { heads, toggle } = useCircuit()

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value })

  const run = async () => {
    setBusy(true); setError(null); setData(null)
    try { setData(await api('patching', { ...form, kind })) }
    catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  const isHeadView = data && data.kind !== 'resid_pre'

  return (
    <div className="flex flex-col gap-4">
      <Explainer>
        The causal workhorse: run the corrupt prompt, overwrite one component with its
        activation from the clean run, and see how much of the correct behaviour comes
        back. <b>eap</b> approximates the full sweep in one backward pass;
        <b> head</b> is the exact 144-forward-pass sweep; <b>resid</b> localises the
        information by layer × position. Click bright heads to add them to the circuit,
        then take them to the Ablation and Faithfulness panels.
      </Explainer>
      <details className="group rounded-lg border border-[var(--line)] bg-[var(--surface)]">
        <summary className="cursor-pointer list-none px-4 py-2.5 text-[13px] text-[var(--text-dim)] hover:text-[var(--text)]">
          <span className="text-[var(--accent)]">Where this happens</span> — Patching overwrites one attention head’s output — the point marked below — and re-runs everything downstream of it.
        </summary>
        <div className="border-t border-[var(--line-soft)] p-5">
          <Anatomy active="attn" compact />
        </div>
      </details>
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <Field label="clean prompt"><TextInput value={form.clean} onChange={set('clean')} /></Field>
        <Field label="corrupt prompt (same token length)"><TextInput value={form.corrupt} onChange={set('corrupt')} /></Field>
      </div>
      <Toolbar>
        <Field label="correct answer"><TextInput value={form.correct} onChange={set('correct')} /></Field>
        <Field label="wrong answer"><TextInput value={form.wrong} onChange={set('wrong')} /></Field>
        <Field label="method">
          <Select value={kind} onChange={(e) => setKind(e.target.value)} options={['eap', 'head', 'resid']} />
        </Field>
        <RunButton busy={busy} onClick={run}>{kind === 'head' ? 'Run (slow, exact)' : 'Run'}</RunButton>
      </Toolbar>
      <CircuitChips />
      <ErrorNote error={error} />
      {data?.warning && <Note tone="warn">{data.warning}</Note>}
      {data && (
        <Card title={`${data.kind} — clean logit diff ${data.clean_logit_diff.toFixed(2)}, corrupt ${data.corrupt_logit_diff.toFixed(2)}`}>
          <Heatmap
            scores={data.scores}
            rowLabels={data.row_labels}
            colLabels={data.col_labels}
            vmin={-0.5}
            vmax={0.5}
            onCellClick={isHeadView ? (i, j) => toggle(i, j) : undefined}
            isSelected={isHeadView ? (i, j) => heads.some(([l, h]) => l === i && h === j) : undefined}
          />
          <div className="mt-3 text-sm text-[var(--text-dim)]">
            top: {data.top.slice(0, 5).map((t) => `${t.row}${t.col} (${t.score.toFixed(2)})`).join(' · ')}
          </div>
        </Card>
      )}
    </div>
  )
}
