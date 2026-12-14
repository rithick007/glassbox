import { useState } from 'react'
import { api } from '../api'
import { Card, ErrorNote, Field, Note, RunButton, Select, TextInput, Toolbar } from '../components/ui'
import { UseCircuitButton } from '../circuit'
import { componentLabel } from '../circuitContext'

const formatScore = (value) => Number.isFinite(value) ? value.toFixed(3) : 'Unavailable'

function PathChart({ points, width = 520, height = 220 }) {
  const pad = 36
  const scores = points.flatMap(({ sufficiency, necessity }) => [sufficiency, necessity]).filter(Number.isFinite)
  const min = Math.min(-0.1, ...scores)
  const max = Math.max(1.1, ...scores)
  const maxSize = Math.max(...points.map((p) => p.size))
  const x = (s) => pad + ((s - 1) / Math.max(maxSize - 1, 1)) * (width - 2 * pad)
  const yScale = (value) => height - pad - (value - min) / (max - min) * (height - 2 * pad)
  const line = (key, color) => (
    <>
      {points.map((point, index) => {
        const value = point[key]
        if (!Number.isFinite(value)) return null
        const previous = points[index - 1]
        return (
          <g key={point.size}>
            {Number.isFinite(previous?.[key]) && <line x1={x(previous.size)} y1={yScale(previous[key])} x2={x(point.size)} y2={yScale(value)} stroke={color} strokeWidth={2} />}
            <circle cx={x(point.size)} cy={yScale(value)} r={3} fill={color} />
          </g>
        )
      })}
    </>
  )
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full max-w-[520px]" role="img" aria-label="Sufficiency and necessity by circuit size">
      {[0, 0.5, 1.0].map((v) => (
        <g key={v}>
          <line x1={pad} x2={width - pad} y1={yScale(v)} y2={yScale(v)} stroke="#3f3f46" strokeDasharray="3 3" />
          <text x={6} y={yScale(v) + 4} className="fill-zinc-500 text-[10px]">{v.toFixed(1)}</text>
        </g>
      ))}
      {points.map((p) => (
        <text key={p.size} x={x(p.size)} y={height - pad + 14} textAnchor="middle" className="fill-zinc-500 text-[10px]">{p.size}</text>
      ))}
      {line('sufficiency', '#38bdf8')}
      {line('necessity', '#f59e0b')}
      <text x={width - pad} y={16} textAnchor="end" className="fill-sky-400 text-xs">sufficiency</text>
      <text x={width - pad} y={30} textAnchor="end" className="fill-amber-500 text-xs">necessity</text>
    </svg>
  )
}

export default function SearchPanel() {
  const [metric, setMetric] = useState('logit_diff')
  const [ablation, setAblation] = useState('patch')
  const [maxSize, setMaxSize] = useState('6')
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const size = Number(maxSize)

  const run = async () => {
    setBusy(true); setError(null); setData(null)
    try {
      setData(await api('search', { metric, ablation, n_pairs: 8, pool_size: 12, max_size: size }))
    } catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  return (
    <div className="flex flex-col gap-4">
      <Note>
        Top-k picks components by their <i>individual</i> score. But components interact —
        two that each look worthless can carry the behaviour together — so the best set of
        size k is often not the k best components.
      </Note>
      <Toolbar>
        <Field label="metric"><Select value={metric} onChange={(e) => setMetric(e.target.value)} options={['logit_diff', 'prob_diff', 'kl']} /></Field>
        <Field label="ablation"><Select value={ablation} onChange={(e) => setAblation(e.target.value)} options={['patch', 'zero', 'mean', 'resample']} /></Field>
        <Field label="max components"><TextInput type="number" min="1" max="12" step="1" value={maxSize} onChange={(e) => setMaxSize(e.target.value)} className="w-24" /></Field>
        <RunButton busy={busy} onClick={run} disabled={!Number.isInteger(size) || size < 1 || size > 12}>Search</RunButton>
      </Toolbar>
      <ErrorNote error={error} />
      {data?.warning && <Note tone="warn">{data.warning}</Note>}
      {data && (
        <Card title={`greedy path · ${data.metric} / ${data.ablation} · n=${data.n_pairs} IOI pairs`}>
          {data.points.length > 0 && <PathChart points={data.points} />}
          {data.points.length === 0 && <p className="text-sm text-[var(--text-mute)]">Search returned no circuits.</p>}
          {data.points.length > 0 && <div className="mt-2 overflow-x-auto"><table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-[var(--text-mute)]">
                <th className="py-1 pr-3">size</th><th className="py-1 pr-3">sufficiency</th>
                <th className="py-1 pr-3">necessity</th><th className="py-1 pr-3">circuit</th><th />
              </tr>
            </thead>
            <tbody>
              {data.points.map((p) => (
                <tr key={p.size} className="border-t border-[var(--line)]">
                  <td className="mono py-1 pr-3">{p.size}</td>
                  <td className="mono py-1 pr-3">{formatScore(p.sufficiency)}</td>
                  <td className="mono py-1 pr-3">{formatScore(p.necessity)}</td>
                  <td className="mono py-1 pr-3 text-[var(--text-dim)]">{p.circuit.map(componentLabel).join(' ')}</td>
                  <td className="py-1">
                    <UseCircuitButton circuit={p.circuit} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table></div>}
        </Card>
      )}
    </div>
  )
}
