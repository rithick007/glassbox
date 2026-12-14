import { useState } from 'react'
import { api, IOI } from '../api'
import { Card, ErrorNote, Field, Note, RunButton, Select, TextInput, Toolbar } from '../components/ui'
import Anatomy from '../components/Anatomy'
import { CircuitChips } from '../circuit'
import { useCircuit } from '../circuitContext'

function Score({ label, hint, value, ci, domain }) {
  const available = Number.isFinite(value)
  const hasInterval = ci?.length === 2 && ci.every(Number.isFinite)
  const [min, max] = domain
  const position = (score) => (100 * (score - min)) / (max - min)
  const color = value < 0 ? 'var(--neg)' : 'var(--accent)'
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4">
        <span className="text-sm font-medium text-[var(--text)]">{label}</span>
        <span className="mono text-lg font-semibold" style={{ color: available ? color : 'var(--text-mute)' }}>
          {available ? value.toFixed(3) : 'Unavailable'}
          {hasInterval && (
            <span className="ml-1.5 text-[11px] font-normal text-[var(--text-mute)]">
              95% CI [{ci[0].toFixed(3)}, {ci[1].toFixed(3)}]
            </span>
          )}
        </span>
      </div>
      {available && (
        <div aria-hidden="true" className="mx-2 mb-4 mt-1.5">
          <div className="relative h-2 rounded-full bg-[var(--surface-2)]">
            {[0, 1].map((reference) => (
              <span key={reference} className="absolute inset-y-0 w-px bg-[var(--text-mute)]" style={{ left: `${position(reference)}%` }}>
                <span className="mono absolute top-full -translate-x-1/2 pt-0.5 text-[10px] text-[var(--text-mute)]">{reference}</span>
              </span>
            ))}
            {hasInterval && (
              <span className="absolute top-1/2 h-px -translate-y-1/2" style={{
                left: `${position(ci[0])}%`, width: `${position(ci[1]) - position(ci[0])}%`, background: color,
              }} />
            )}
            <span className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full" style={{ left: `${position(value)}%`, background: color }} />
          </div>
        </div>
      )}
      <span className="text-[11px] text-[var(--text-mute)]">{hint}</span>
    </div>
  )
}

export default function FaithfulnessPanel() {
  const [form, setForm] = useState({ ...IOI })
  const [task, setTask] = useState('ioi')
  const [metric, setMetric] = useState('logit_diff')
  const [ablation, setAblation] = useState('patch')
  const [scope, setScope] = useState('heads + MLPs')
  const [nPairs, setNPairs] = useState('16')
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const { heads } = useCircuit()
  const pairCount = Number(nPairs)
  const isSinglePair = pairCount === 1
  const validPairCount = Number.isInteger(pairCount) && pairCount >= 1 && pairCount <= 64
  const validPair = Object.values(form).every((value) => value.trim()) && form.correct !== form.wrong
  const scoreValues = [data?.sufficiency, data?.necessity, ...(data?.sufficiency_ci ?? []), ...(data?.necessity_ci ?? [])]
    .filter(Number.isFinite)
  const domain = [Math.min(-0.1, ...scoreValues), Math.max(1.1, ...scoreValues)]

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value })

  const run = async () => {
    setBusy(true); setError(null); setData(null)
    try {
      setData(await api('faithfulness', {
        ...form, circuit: heads, task: isSinglePair ? 'ioi' : task, metric, ablation,
        include_mlps: scope === 'heads + MLPs',
        n_ioi_pairs: pairCount,
      }))
    } catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  return (
    <div className="flex flex-col gap-4">
      <Note>
        Start with <b>scope</b>. It decides what counts as “everything else”. The
        64-pair reference experiment scores the three IOI name-mover heads at about <b>1.07</b> under
        <i> heads only</i> and <b>0.01</b> under <i>heads + MLPs</i> using the same prompts.
      </Note>
      <details className="group rounded-lg border border-[var(--line)] bg-[var(--surface)]">
        <summary className="cursor-pointer list-none px-4 py-2.5 text-[13px] text-[var(--text-dim)] hover:text-[var(--text)]">
          <span className="text-[var(--accent)]">Where this happens</span> — Sufficiency measures what survives when components outside the circuit are ablated.
        </summary>
        <div className="border-t border-[var(--line-soft)] p-5">
          <Anatomy active="mlp" compact />
        </div>
      </details>
      <Toolbar>
        <Field label="task"><Select value={isSinglePair ? 'custom' : task} disabled={isSinglePair} onChange={(e) => setTask(e.target.value)} options={isSinglePair ? [{ value: 'custom', label: 'Custom pair' }] : ['ioi', 'greater_than', 'acronym']} /></Field>
        <Field label="scope" hint="what counts as everything else">
          <Select value={scope} onChange={(e) => setScope(e.target.value)} options={['heads + MLPs', 'heads only']} />
        </Field>
        <Field label="metric"><Select value={metric} onChange={(e) => setMetric(e.target.value)} options={['logit_diff', 'prob_diff', 'kl']} /></Field>
        <Field label="ablation"><Select value={ablation} onChange={(e) => setAblation(e.target.value)} options={['patch', 'zero', 'mean', 'resample']} /></Field>
        <Field label="prompt pairs" hint="1 = custom pair"><TextInput type="number" min="1" max="64" step="1" value={nPairs} onChange={(e) => setNPairs(e.target.value)} style={{ width: 86 }} /></Field>
        <RunButton busy={busy} onClick={run} disabled={!validPairCount || (isSinglePair && !validPair) || heads.length === 0}>
          Measure
        </RunButton>
      </Toolbar>
      {isSinglePair && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <Field label="clean prompt"><TextInput value={form.clean} onChange={set('clean')} maxLength={2000} /></Field>
          <Field label="corrupt prompt"><TextInput value={form.corrupt} onChange={set('corrupt')} maxLength={2000} /></Field>
          <Field label="correct answer token"><TextInput value={form.correct} onChange={set('correct')} /></Field>
          <Field label="distractor answer token"><TextInput value={form.wrong} onChange={set('wrong')} /></Field>
          <p className="text-xs text-[var(--text-mute)] sm:col-span-2">Use prompts of equal token length and two distinct single-token answers. Include leading spaces where they belong, as in “ Mary”.</p>
        </div>
      )}
      <CircuitChips />
      <ErrorNote error={error} />
      {data && (
        <Card title={`${data.labels.join(' ')} · ${data.metric} / ${data.ablation} · scope=${data.scope} · n=${data.n_pairs}`}>
          <div className="flex flex-col gap-4">
            <Score label="Sufficiency" hint="How much of the behaviour survives with the circuit kept"
                   value={data.sufficiency} ci={data.sufficiency_ci} domain={domain} />
            <Score label="Necessity" hint="How much of the behaviour is lost when the circuit is removed"
                   value={data.necessity} ci={data.necessity_ci} domain={domain} />
            <p className="text-xs text-[var(--text-mute)]">Scores are relative to the chosen ablation reference. Values can fall below 0 or exceed 1.{data.n_pairs === 1 && ' A single pair gives no confidence interval.'}</p>
          </div>
          {data.scope === 'heads_only' && (
            <div className="mt-5">
              <Note tone="warn">
                Heads-only scoring leaves MLPs intact. Repeat with heads + MLPs to test how the same circuit fares when both kinds of components can be ablated.
              </Note>
            </div>
          )}
        </Card>
      )}
    </div>
  )
}
