import { useState } from 'react'
import { api, IOI } from '../api'
import { Card, ErrorNote, Explainer, Field, RunButton, TextInput } from '../components/ui'
import Anatomy from '../components/Anatomy'

// Rank on a log scale as a bar (rank 0 = full bar), plus the probability climb.
export default function LogitLensPanel() {
  const [prompt, setPrompt] = useState(IOI.clean)
  const [target, setTarget] = useState(IOI.correct)
  const [data, setData] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  const run = async () => {
    setBusy(true); setError(null)
    try { setData(await api('logit-lens', { prompt, target: target || null, top_k: 3 })) }
    catch (e) { setError(e.message) }
    finally { setBusy(false) }
  }

  const maxProb = data ? Math.max(...data.layers.map((l) => l.target_prob ?? 0), 1e-9) : 1

  return (
    <div className="flex flex-col gap-4">
      <Explainer>
        Decode the residual stream at <em>every</em> layer through the model's final
        read-out: the answer starts as noise and crystallises somewhere in the middle
        layers. Watching where it snaps into focus tells you at which depth the
        computation actually happens.
      </Explainer>
      <details className="group rounded-lg border border-[var(--line)] bg-[var(--surface)]">
        <summary className="cursor-pointer list-none px-4 py-2.5 text-[13px] text-[var(--text-dim)] hover:text-[var(--text)]">
          <span className="text-[var(--accent)]">Where this happens</span> — The logit lens reads the shared stream at every layer and decodes it early, as if the model stopped there.
        </summary>
        <div className="border-t border-[var(--line-soft)] p-5">
          <Anatomy active="resid" compact />
        </div>
      </details>
      <div className="flex items-end gap-3">
        <Field label="prompt" className="flex-1">
          <TextInput value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        </Field>
        <Field label="track token (e.g. ' Mary')">
          <TextInput value={target} onChange={(e) => setTarget(e.target.value)} />
        </Field>
        <RunButton busy={busy} onClick={run} />
      </div>
      <ErrorNote error={error} />
      {data && (
        <Card title={`prediction by depth${data.target ? ` — tracking ${JSON.stringify(data.target)}` : ''}`}>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-[var(--text-mute)]">
                <th className="py-1 pr-4">depth</th>
                <th className="py-1 pr-4">top guess</th>
                {data.target && <th className="py-1 pr-4">p(target)</th>}
                {data.target && <th className="py-1">rank of target</th>}
              </tr>
            </thead>
            <tbody>
              {data.layers.map((l) => (
                <tr key={l.label} className="border-t border-[var(--line)]">
                  <td className="mono py-1 pr-4 text-[var(--text-dim)]">{l.label}</td>
                  <td className="mono py-1 pr-4">{JSON.stringify(l.top_tokens[0])} <span className="text-[var(--text-mute)]">{(l.top_probs[0] * 100).toFixed(1)}%</span></td>
                  {data.target && (
                    <td className="py-1 pr-4">
                      <div className="flex items-center gap-2">
                        <div className="h-3 w-40 rounded bg-[var(--surface-2)]">
                          <div className="h-3 rounded bg-emerald-500" style={{ width: `${((l.target_prob ?? 0) / maxProb) * 100}%` }} />
                        </div>
                        <span className="mono text-xs text-[var(--text-dim)]">{((l.target_prob ?? 0) * 100).toFixed(2)}%</span>
                      </div>
                    </td>
                  )}
                  {data.target && <td className="mono py-1 text-[var(--text-dim)]">{l.target_rank}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  )
}
