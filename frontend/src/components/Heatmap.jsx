import { useState } from 'react'
import { scaleDiverging } from 'd3-scale'
import { interpolateRdBu } from 'd3-scale-chromatic'

// A generic SVG heatmap for score grids (patching results, attention).
// Diverging blue↔red around zero, hover tooltip, optional cell clicks
// (used to pick heads for a circuit).
export default function Heatmap({
  scores,
  rowLabels,
  colLabels,
  vmin = -1,
  vmax = 1,
  cell = 26,
  onCellClick,
  isSelected,
}) {
  const [hover, setHover] = useState(null)
  const color = scaleDiverging(interpolateRdBu).domain([vmax, 0, vmin])
  const left = 44
  const top = 30
  const w = left + scores[0].length * cell
  const h = top + scores.length * cell

  return (
    <div className="relative inline-block">
      <svg width={w} height={h} className="select-none">
        {colLabels.map((c, j) => (
          <text key={j} x={left + j * cell + cell / 2} y={top - 8} textAnchor="middle" className="fill-zinc-500 text-[10px]">
            {c.length > 5 ? c.slice(0, 5) : c}
          </text>
        ))}
        {rowLabels.map((r, i) => (
          <text key={i} x={left - 6} y={top + i * cell + cell / 2 + 3} textAnchor="end" className="fill-zinc-500 text-[10px]">
            {r}
          </text>
        ))}
        {scores.map((row, i) =>
          row.map((v, j) => (
            <rect
              key={`${i}-${j}`}
              x={left + j * cell}
              y={top + i * cell}
              width={cell - 1}
              height={cell - 1}
              rx={2}
              fill={color(v)}
              stroke={isSelected?.(i, j) ? '#facc15' : 'none'}
              strokeWidth={2}
              className={onCellClick ? 'cursor-pointer' : ''}
              onMouseEnter={() => setHover({ i, j, v })}
              onMouseLeave={() => setHover(null)}
              onClick={() => onCellClick?.(i, j, v)}
            />
          )),
        )}
      </svg>
      {hover && (
        <div className="pointer-events-none absolute rounded bg-[var(--surface-2)] px-2 py-1 text-xs text-[var(--text)] shadow"
          style={{ left: left + hover.j * cell + cell, top: top + hover.i * cell - 8 }}>
          {rowLabels[hover.i]} · {colLabels[hover.j]} : {hover.v.toFixed(3)}
        </div>
      )}
    </div>
  )
}
