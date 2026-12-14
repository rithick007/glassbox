import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { Card, ErrorNote, Field, Note, RunButton, Select, TextInput, Toolbar } from '../components/ui'
import { UseCircuitButton } from '../circuit'
import { componentLabel } from '../circuitContext'

const formatScore = (value) => Number.isFinite(value) ? value.toFixed(2) : 'Unavailable'

// Which tools actually intervene on the model. Observational tools describe it;
// only these can ground a causal claim, so the log colours them differently —
// the visual difference between "looked at" and "measured" is the whole point.
const CAUSAL = new Set(['attribution_ranking', 'exact_head_patching', 'ablate', 'score_circuit'])

function EvidenceRow({ ev }) {
  const causal = CAUSAL.has(ev.tool)
  return (
    <div className="grid grid-cols-[auto_1fr_auto] gap-x-3 gap-y-1 border-t border-[var(--line)] py-1.5 text-sm sm:grid-cols-[auto_11rem_minmax(0,1fr)_4rem]">
      <span className="mono w-6 shrink-0 text-right text-[var(--text-mute)]">{ev.step}</span>
      <span
        className={`mono min-w-0 break-all ${causal ? 'text-[var(--accent)]' : 'text-[var(--text-mute)]'}`}
        title={causal ? 'causal intervention' : 'observational'}
      >
        {ev.tool}
      </span>
      <span className="col-span-3 row-start-2 whitespace-pre-wrap break-words text-[var(--text-dim)] sm:col-span-1 sm:col-start-3 sm:row-start-1">{ev.summary.split('\n')[0]}</span>
      <span className="mono w-16 shrink-0 text-right text-[var(--text-mute)]">{ev.forward_passes || ''}</span>
    </div>
  )
}

function ScoreTable({ comparison }) {
  const rows = [{ ...comparison.agent, name: 'agent' }, ...comparison.baselines]
  return (
    <div className="overflow-x-auto"><table className="w-full text-sm">
      <thead>
        <tr className="text-left text-xs text-[var(--text-mute)]">
          <th className="py-1 pr-3">method</th><th className="py-1 pr-3">k</th>
          <th className="py-1 pr-3">sufficiency</th><th className="py-1 pr-3">necessity</th>
          <th className="py-1 pr-3">F1 vs human</th><th className="py-1 pr-3">circuit</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.name} className={`border-t border-[var(--line)] ${r.name === 'agent' ? 'bg-sky-950/30' : ''}`}>
            <td className="py-1 pr-3 text-[var(--text-dim)]">{r.name}</td>
            <td className="mono py-1 pr-3">{r.size}</td>
            <td className="mono py-1 pr-3">{formatScore(r.sufficiency)}</td>
            <td className="mono py-1 pr-3">{formatScore(r.necessity)}</td>
            <td className="mono py-1 pr-3">{formatScore(r.f1)}</td>
            <td className="mono py-1 pr-3 text-xs text-[var(--text-mute)]">
              {r.circuit.map(componentLabel).join(' ')}
            </td>
          </tr>
        ))}
      </tbody>
    </table></div>
  )
}

export default function AgentPanel() {
  const [blind, setBlind] = useState('grounded')
  const [maxSteps, setMaxSteps] = useState('14')
  const [budget, setBudget] = useState('1500')
  const [run, setRun] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const poll = useRef(null)
  const requestId = useRef(0)
  const steps = Number(maxSteps)
  const maxPasses = Number(budget)
  const validLimits = Number.isInteger(steps) && steps >= 2 && steps <= 30
    && Number.isInteger(maxPasses) && maxPasses >= 200 && maxPasses <= 6000

  // Stop polling when the panel unmounts, or a long run keeps firing requests
  // at a backend nobody is listening to.
  useEffect(() => () => {
    requestId.current += 1
    clearTimeout(poll.current)
  }, [])

  const start = async () => {
    setBusy(true); setError(null); setRun(null)
    const id = ++requestId.current
    clearTimeout(poll.current)
    const fail = (error) => {
      if (id !== requestId.current) return
      setBusy(false)
      setError(error.message)
    }
    try {
      const { run_id } = await api('agent/start', {
        blind: blind === 'blind',
        max_steps: steps,
        max_forward_passes: maxPasses,
        n_train_pairs: 8,
      })
      if (id !== requestId.current) return
      const refresh = async () => {
        try {
          const state = await api(`agent/status/${run_id}`)
          if (id !== requestId.current) return
          setRun(state)
          if (state.status === 'running') {
            poll.current = setTimeout(refresh, 1500)
          } else {
            setBusy(false)
            if (state.status === 'error') setError(state.error)
          }
        } catch (error) { fail(error) }
      }
      void refresh()
    } catch (error) { fail(error) }
  }

  const evidence = run?.evidence ?? []
  const causalCount = evidence.filter((e) => CAUSAL.has(e.tool)).length
  const passes = evidence.reduce((a, e) => a + (e.forward_passes || 0), 0)

  return (
    <div className="flex flex-col gap-4">
      <Note>
        Compare <b>grounded</b> runs, where the agent can measure the circuit, with
        <b> blind</b> runs, which use observational tools. The agent needs a configured provider and may consume API quota.
      </Note>

      <Toolbar>
        <Field label="condition">
          <Select value={blind} onChange={(e) => setBlind(e.target.value)} options={['grounded', 'blind']} />
        </Field>
        <Field label="max steps">
          <TextInput type="number" min="2" max="30" step="1" value={maxSteps} onChange={(e) => setMaxSteps(e.target.value)} style={{ width: 76 }} />
        </Field>
        <Field label="budget (fwd passes)">
          <TextInput type="number" min="200" max="6000" step="1" value={budget} onChange={(e) => setBudget(e.target.value)} style={{ width: 90 }} />
        </Field>
        <RunButton busy={busy} onClick={start} disabled={!validLimits}>Run agent</RunButton>
      </Toolbar>
      <ErrorNote error={error} />

      {run && run.status !== 'error' && (
        <Card
          title={`evidence log · ${evidence.length} steps · ${causalCount} causal · ${passes} forward passes`}
        >
          {evidence.length === 0 && (
            <p className="text-sm text-[var(--text-mute)]">Loading the model and orienting…</p>
          )}
          <div className="max-h-96 overflow-y-auto">
            {evidence.map((ev) => <EvidenceRow key={ev.step} ev={ev} />)}
          </div>
          {run.status === 'running' && (
            <p className="mt-2 animate-pulse text-xs text-[var(--accent)]">agent is working…</p>
          )}
        </Card>
      )}

      {run?.status === 'done' && (
        <>
          <Card title={`verdict · stopped because: ${run.run.stop_reason}`}>
            <div className="mb-3 flex flex-wrap items-center gap-3">
              <span className="mono text-lg text-[var(--accent)]">
                {run.run.circuit.map(componentLabel).join('  ') || '(no circuit submitted)'}
              </span>
              <UseCircuitButton circuit={run.run.circuit} />
            </div>
            <p className="mb-3 text-xs text-[var(--text-mute)]">
              Grounding rate {formatScore(run.comparison.agent.grounding_rate)}. This is the fraction of
              submitted components the agent measured.
            </p>
            <p className="max-w-3xl whitespace-pre-wrap text-sm leading-relaxed text-[var(--text-dim)]">
              {run.run.rationale}
            </p>
          </Card>
          <Card title={`scored on ${run.comparison.n_heldout} held-out prompts · ${run.comparison.metric} / ${run.comparison.ablation}`}>
            <ScoreTable comparison={run.comparison} />
          </Card>
        </>
      )}
    </div>
  )
}
