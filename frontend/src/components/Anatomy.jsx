/**
 * Anatomy — what a transformer actually looks like, and where each tool cuts.
 *
 * The hardest thing to convey about this project is not any single technique,
 * it is *where* a technique operates. "Activation patching overwrites hook_z"
 * means nothing until you can see that hook_z is the output of one attention
 * head, on its way into a shared stream that everything downstream reads.
 *
 * So this is one diagram, used everywhere, with a highlight that moves. The
 * panels pass `active` and the same picture answers "which part of the model am
 * I touching right now?" Reusing one diagram is the point: a reader builds a
 * single mental model of the network rather than a new one per screen.
 */

import { useState } from 'react'
import { STAGES } from './anatomyStages'

const ACCENT = 'var(--accent)'
const LINE = 'var(--line)'
const DIM = 'var(--text-mute)'

function Box({ x, y, w, h, label, sub, hot, onHover, rx = 6 }) {
  return (
    <g
      onMouseEnter={onHover}
      style={{ cursor: onHover ? 'pointer' : 'default' }}
      className="transition-opacity"
      opacity={hot === false ? 0.35 : 1}
    >
      <rect
        x={x} y={y} width={w} height={h} rx={rx}
        fill={hot ? 'var(--accent-soft)' : 'var(--surface-2)'}
        stroke={hot ? ACCENT : LINE}
        strokeWidth={hot ? 1.6 : 1}
      />
      <text
        x={x + w / 2} y={y + h / 2 + (sub ? -3 : 4)}
        textAnchor="middle"
        fontSize="11"
        fontWeight="600"
        fill={hot ? ACCENT : 'var(--text)'}
      >
        {label}
      </text>
      {sub && (
        <text x={x + w / 2} y={y + h / 2 + 10} textAnchor="middle" fontSize="8.5" fill={DIM}>
          {sub}
        </text>
      )}
    </g>
  )
}

function Arrow({ x1, y1, x2, y2, hot, dashed }) {
  return (
    <line
      x1={x1} y1={y1} x2={x2} y2={y2}
      stroke={hot ? ACCENT : LINE}
      strokeWidth={hot ? 1.8 : 1.2}
      strokeDasharray={dashed ? '3 3' : undefined}
      markerEnd={`url(#${hot ? 'arrowHot' : 'arrow'})`}
      opacity={hot === false ? 0.35 : 1}
    />
  )
}

export default function Anatomy({ active, compact = false }) {
  const [hover, setHover] = useState(null)
  const focus = hover || active
  const isHot = (key) => (focus ? focus === key : undefined)

  const W = 620
  const midX = W / 2

  // Vertical layout, output at the top: the direction depth is drawn in every
  // paper the reader will meet next.
  // Box tops, not centres — the arrows between them are drawn edge-to-edge, and
  // an off-by-a-box-height here is the difference between a diagram and a pile.
  const yLogits = 18
  const hLogits = 28
  const yUnembed = 78
  const hUnembed = 26
  const yTopStream = 124
  const yLayerHi = 150
  const yLayerLo = compact ? 232 : 268
  // The dashed "one layer" frame has to clear the MLP box, which hangs lowest.
  const hLayerBox = yLayerLo + 54 - yLayerHi
  const yBotStream = yLayerLo + 62
  const yEmbed = yBotStream + 30
  const yTokens = yEmbed + 46
  // Derive the canvas from the content rather than a guessed constant, so the
  // legend under the token box can never fall outside the viewBox.
  const H = yTokens + 56

  const detail = STAGES[focus] || null

  return (
    <div className="flex flex-col gap-4 lg:flex-row lg:items-start">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full lg:max-w-[620px]"
        onMouseLeave={() => setHover(null)}
      >
        <defs>
          <marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="2.5" orient="auto">
            <path d="M0,0 L6,2.5 L0,5 Z" fill={LINE} />
          </marker>
          <marker id="arrowHot" markerWidth="7" markerHeight="7" refX="6" refY="2.5" orient="auto">
            <path d="M0,0 L6,2.5 L0,5 Z" fill={ACCENT} />
          </marker>
        </defs>

        {/* Prediction */}
        <Box x={midX - 70} y={yLogits} w={140} h={hLogits} label="Next-word scores"
             hot={isHot('logits')} onHover={() => setHover('logits')} />
        <Arrow x1={midX} y1={yUnembed - 4} x2={midX} y2={yLogits + hLogits + 2} hot={isHot('unembed')} />

        {/* Unembed */}
        <Box x={midX - 60} y={yUnembed} w={120} h={hUnembed} label="Unembed"
             hot={isHot('unembed')} onHover={() => setHover('unembed')} />
        <Arrow x1={midX} y1={yTopStream - 2} x2={midX} y2={yUnembed + hUnembed + 2} hot={isHot('resid')} />

        {/* The residual stream: one continuous spine behind the layers. */}
        <rect
          x={midX - 5} y={yTopStream} width={10} height={yBotStream - yTopStream}
          rx={5}
          fill={isHot('resid') ? 'var(--accent-soft)' : 'var(--surface-2)'}
          stroke={isHot('resid') ? ACCENT : LINE}
          strokeWidth={isHot('resid') ? 1.6 : 1}
          onMouseEnter={() => setHover('resid')}
          style={{ cursor: 'pointer' }}
          opacity={isHot('resid') === false ? 0.4 : 1}
        />
        <text
          x={midX + 14} y={(yTopStream + yBotStream) / 2}
          fontSize="9.5" fill={isHot('resid') ? ACCENT : DIM}
          transform={`rotate(-90 ${midX + 14} ${(yTopStream + yBotStream) / 2})`}
          textAnchor="middle"
        >
          residual stream
        </text>

        {/* One layer, opened up. The dashed "..." above stands for the other 11
            so the reader knows this repeats without us drawing it 12 times. */}
        <text x={midX} y={yLayerHi - 12} textAnchor="middle" fontSize="9" fill={DIM}>
          ⋮ layers 1–11 repeat this ⋮
        </text>

        <rect
          x={40} y={yLayerHi} width={W - 80} height={hLayerBox}
          rx={10} fill="none" stroke={LINE} strokeDasharray="4 4"
        />
        <text x={54} y={yLayerHi + 16} fontSize="9" fontWeight="600" fill={DIM}>
          ONE LAYER
        </text>

        {/* Attention: reads left of the spine, writes back into it. */}
        <Box
          x={70} y={yLayerHi + 26} w={175} h={compact ? 46 : 58}
          label="Attention · 12 heads"
          sub="moves info between words"
          hot={isHot('attn')} onHover={() => setHover('attn')}
        />
        {/* Two lines, not one: on one line this runs past the dashed frame. */}
        {!compact && (
          <>
            <text x={157} y={yLayerHi + 98} textAnchor="middle" fontSize="8.5" fill={DIM}>
              each head: Q (what am I looking for)
            </text>
            <text x={157} y={yLayerHi + 110} textAnchor="middle" fontSize="8.5" fill={DIM}>
              K (what do I offer) · V (what I copy)
            </text>
          </>
        )}
        <Arrow x1={midX - 6} y1={yLayerHi + 50} x2={247} y2={yLayerHi + 50} hot={isHot('attn')} />
        <Arrow x1={70} y1={yLayerHi + 68} x2={midX - 8} y2={yLayerHi + 68} hot={isHot('attn')} dashed />

        {/* MLP: mirrored on the right. */}
        <Box
          x={W - 245} y={yLayerLo - (compact ? 6 : 8)} w={175} h={compact ? 44 : 50}
          label="MLP"
          sub="thinks in place"
          hot={isHot('mlp')} onHover={() => setHover('mlp')}
        />
        <Arrow x1={midX + 6} y1={yLayerLo + 12} x2={W - 247} y2={yLayerLo + 12} hot={isHot('mlp')} />
        <Arrow x1={W - 70} y1={yLayerLo + 30} x2={midX + 8} y2={yLayerLo + 30} hot={isHot('mlp')} dashed />

        {/* Input side */}
        <Arrow x1={midX} y1={yEmbed - 4} x2={midX} y2={yBotStream + 4} hot={isHot('embed')} />
        <Box x={midX - 60} y={yEmbed} w={120} h={26} label="Embedding"
             hot={isHot('embed')} onHover={() => setHover('embed')} />
        <Arrow x1={midX} y1={yTokens - 4} x2={midX} y2={yEmbed + 28} hot={isHot('tokens')} />
        <Box x={midX - 90} y={yTokens} w={180} h={28} label='"…John gave a drink to"'
             hot={isHot('tokens')} onHover={() => setHover('tokens')} />

        <text x={midX} y={yTokens + 44} textAnchor="middle" fontSize="9" fill={DIM}>
          solid = reads from the stream · dashed = adds its result back
        </text>
      </svg>

      {/* The caption panel. Fixed height so hovering does not reflow the page —
          a diagram that jumps as you explore is unusable. */}
      <div className="min-h-[150px] flex-1 rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5">
        {detail ? (
          <>
            <div className="eyebrow mb-2">{detail.label}</div>
            <p className="text-sm leading-relaxed text-[var(--text-dim)]">{detail.plain}</p>
            {detail.tool && (
              <p className="mt-3 border-t border-[var(--line-soft)] pt-3 text-xs text-[var(--accent)]">
                {detail.tool}
              </p>
            )}
          </>
        ) : (
          <>
            <div className="eyebrow mb-2">Anatomy</div>
            <p className="text-sm leading-relaxed text-[var(--text-dim)]">
              Hover any part to see what it does. The short version: text enters at the
              bottom, every layer reads from a shared workspace and adds its own
              contribution back, and the final contents become a score for each possible
              next word.
            </p>
          </>
        )}
      </div>
    </div>
  )
}
