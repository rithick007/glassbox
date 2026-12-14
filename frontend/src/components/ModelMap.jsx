/**
 * ModelMap — the picture of the model that everything else refers back to.
 *
 * A transformer is hard to hold in your head as prose: 12 layers, 144 attention
 * heads, 12 MLPs, information flowing upward through a shared residual stream.
 * This renders that literally — one row per layer, heads as a strip of squares,
 * the MLP as a wider block beside them, the residual stream as a spine running
 * up the middle.
 *
 * Every panel can hand it a `scores` map and the same picture becomes a
 * heatmap: which components matter here. Because it is the *same* picture each
 * time, a reader builds one mental model of the network instead of a new one
 * per visualisation.
 */

import { useMemo } from 'react'

// Blue = supports the answer, red = suppresses it. Two hues rather than a
// rainbow, because the sign is the thing a reader needs to see instantly and
// magnitude is secondary. A component with no score falls back to the substrate
// colour, not transparent — every head exists whether or not it was measured,
// and a grid of invisible cells reads as a broken chart.
function heat(v, max) {
  if (v === undefined || v === null || Number.isNaN(v)) return 'var(--surface-2)'
  const t = Math.min(1, Math.abs(v) / (max || 1))
  const a = 0.1 + t * 0.9
  return v >= 0 ? `rgba(56, 189, 248, ${a})` : `rgba(251, 113, 133, ${a})`
}

export default function ModelMap({
  nLayers = 12,
  nHeads = 12,
  scores = {},            // { "L9H9": 0.34, "L8MLP": -0.1 }
  circuit = [],           // ["L9H9", ...] — outlined
  onPick,                 // (label) => void
  height = 300,
  showLabels = true,
  caption,
}) {
  const max = useMemo(() => {
    const vals = Object.values(scores).filter((v) => typeof v === 'number' && !Number.isNaN(v))
    return vals.length ? Math.max(...vals.map(Math.abs)) : 1
  }, [scores])

  const inCircuit = useMemo(() => new Set(circuit), [circuit])
  const rowH = Math.max(10, Math.floor((height - 8) / nLayers))
  const hasScores = Object.keys(scores).length > 0

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-stretch gap-3">
        {showLabels && (
          <div className="flex flex-col-reverse justify-between pb-1 pt-1 text-[9px] text-[var(--text-mute)]">
            {Array.from({ length: nLayers }, (_, l) => (
              <div key={l} style={{ height: rowH }} className="flex items-center">
                L{l}
              </div>
            ))}
          </div>
        )}

        <div className="relative flex-1">
          {/* The residual stream: a spine the layers write into, drawn behind
              everything so it reads as substrate rather than as another item. */}
          <div
            className="pointer-events-none absolute inset-y-0 left-1/2 w-px -translate-x-1/2"
            style={{ background: 'linear-gradient(to top, transparent, var(--line), transparent)' }}
          />

          {/* Layers bottom-up: input at the bottom, output at the top, which is
              how depth is drawn in every paper the reader will meet next. */}
          <div className="flex flex-col-reverse gap-px">
            {Array.from({ length: nLayers }, (_, l) => (
              <div key={l} className="flex items-center gap-1" style={{ height: rowH }}>
                {/* h-full matters: the buttons size at 100%, so without a
                    definite height here the whole head strip collapses to 0. */}
                <div className="flex h-full flex-1 gap-px">
                  {Array.from({ length: nHeads }, (_, h) => {
                    const key = `L${l}H${h}`
                    const v = scores[key]
                    const picked = inCircuit.has(key)
                    return (
                      <button
                        key={h}
                        onClick={onPick ? () => onPick(key) : undefined}
                        title={`${key}${v !== undefined ? ` · ${v.toFixed(3)}` : ''}`}
                        className={`flex-1 rounded-[2px] transition-all duration-150 ${
                          onPick ? 'cursor-pointer hover:scale-125 hover:z-10' : 'cursor-default'
                        }`}
                        style={{
                          height: '100%',
                          background: hasScores ? heat(v, max) : 'var(--surface-2)',
                          boxShadow: picked ? 'inset 0 0 0 1.5px var(--accent)' : 'none',
                        }}
                      />
                    )
                  })}
                </div>
                {/* The MLP sits apart from the heads because it is a different
                    kind of thing: it computes in place rather than moving
                    information between positions. */}
                {(() => {
                  const key = `L${l}MLP`
                  const v = scores[key]
                  const picked = inCircuit.has(key)
                  return (
                    <button
                      onClick={onPick ? () => onPick(key) : undefined}
                      title={`${key}${v !== undefined ? ` · ${v.toFixed(3)}` : ''}`}
                      className={`w-6 shrink-0 rounded-[2px] transition-all duration-150 ${
                        onPick ? 'cursor-pointer hover:scale-110' : 'cursor-default'
                      }`}
                      style={{
                        height: '100%',
                        background: hasScores ? heat(v, max) : 'var(--surface-2)',
                        border: '1px solid var(--line)',
                        boxShadow: picked ? 'inset 0 0 0 1.5px var(--accent)' : 'none',
                      }}
                    />
                  )
                })()}
              </div>
            ))}
          </div>
        </div>
      </div>

      {showLabels && (
        <div className="flex items-center justify-between text-[10px] text-[var(--text-mute)]">
          <span>attention heads (one column per head) · MLP</span>
          {hasScores && (
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-6 rounded-sm" style={{ background: 'rgba(251,113,133,0.85)' }} />
              suppresses
              <span className="mx-1 h-2 w-6 rounded-sm" style={{ background: 'rgba(56,189,248,0.85)' }} />
              supports
            </span>
          )}
        </div>
      )}
      {caption && <p className="text-xs leading-relaxed text-[var(--text-dim)]">{caption}</p>}
    </div>
  )
}
