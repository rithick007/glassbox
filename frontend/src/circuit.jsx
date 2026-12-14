import { useState } from 'react'
import { CircuitContext, useCircuit } from './circuitContext'

// The circuit under investigation, shared across panels: click heads in the
// Patching heatmap, then ablate them or score their faithfulness — the
// discover → intervene → measure loop is the whole point of the tool.
export function CircuitProvider({ children }) {
  const [heads, setHeads] = useState([[9, 9], [9, 6], [10, 0]]) // IOI name movers

  const toggle = (layer, head) =>
    setHeads((hs) => {
      const has = hs.some(([l, h]) => l === layer && h === head)
      return has ? hs.filter(([l, h]) => !(l === layer && h === head)) : [...hs, [layer, head]]
    })

  return (
    <CircuitContext.Provider value={{ heads, toggle, clear: () => setHeads([]), replace: setHeads }}>
      {children}
    </CircuitContext.Provider>
  )
}

export function UseCircuitButton({ circuit }) {
  const { replace } = useCircuit()
  if (circuit.length === 0) return null
  if (circuit.some(([kind]) => kind === 'mlp')) {
    return <span className="text-xs text-[var(--text-mute)]">The circuit editor accepts attention heads only.</span>
  }
  const heads = circuit.map((component) => component.length === 3 ? component.slice(1) : component)
  return (
    <button type="button" onClick={() => replace(heads)} className="text-xs text-[var(--accent)] underline">
      Use as circuit
    </button>
  )
}

export function CircuitChips() {
  const { heads, toggle, clear } = useCircuit()
  return (
    <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-2.5">
      <span className="text-[11px] font-medium text-[var(--text-mute)]">Your circuit</span>
      {heads.length === 0 && (
        <span className="text-xs text-[var(--text-mute)]">
          empty — click cells in the Patching heatmap to add components
        </span>
      )}
      {heads.map(([l, h]) => (
        <button key={`${l}-${h}`} onClick={() => toggle(l, h)}
          className="mono rounded-full border px-2 py-0.5 text-xs transition-colors"
          style={{ borderColor: 'var(--accent-line)', background: 'var(--accent-soft)', color: 'var(--accent)' }}
          title="click to remove">
          L{l}H{h} ×
        </button>
      ))}
      {heads.length > 0 && (
        <button onClick={clear} className="ml-1 text-[11px] text-[var(--text-mute)] hover:text-[var(--text-dim)]">
          clear all
        </button>
      )}
    </div>
  )
}
