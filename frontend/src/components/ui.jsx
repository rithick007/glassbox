// Shared UI atoms. Every panel reads the same way: controls at the top, then
// the result. Consistency here is what lets a reader move between eleven
// different measurements without relearning the layout each time.

export function Field({ label, hint, children, className = '' }) {
  return (
    <label className={`relative flex min-w-0 flex-col gap-1.5 ${className}`}>
      <span className="text-[11px] font-medium text-[var(--text-mute)]">{label}</span>
      {children}
      {/* Absolutely placed: a hint under one control in a row would otherwise
          make that control taller and knock the whole toolbar out of line. */}
      {hint && (
        <span className="absolute left-0 top-full mt-1 whitespace-nowrap text-[10px] text-[var(--text-mute)]">
          {hint}
        </span>
      )}
    </label>
  )
}

const inputBase =
  'rounded-lg border border-[var(--line)] bg-[var(--surface-2)] px-3 py-2 text-sm ' +
  'text-[var(--text)] outline-none transition-colors placeholder:text-[var(--text-mute)] ' +
  'focus:border-[var(--accent-line)]'

export function TextInput(props) {
  return <input {...props} className={`${inputBase} ${props.className || ''}`} />
}

export function Select({ options, ...props }) {
  return (
    <select {...props} className={`${inputBase} cursor-pointer ${props.className || ''}`}>
      {options.map((o) =>
        typeof o === 'string' ? (
          <option key={o} value={o}>{o}</option>
        ) : (
          <option key={o.value} value={o.value}>{o.label}</option>
        ),
      )}
    </select>
  )
}

export function RunButton({ busy, children = 'Run', ...props }) {
  return (
    <button
      {...props}
      type={props.type || 'button'}
      disabled={busy || props.disabled}
      className="flex items-center gap-2 self-end rounded-lg bg-[var(--accent)] px-4 py-2 text-sm font-semibold text-black transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-35"
    >
      {busy && (
        <span className="h-3 w-3 animate-spin rounded-full border-2 border-black/25 border-t-black" />
      )}
      {busy ? 'Running…' : children}
    </button>
  )
}

export function ErrorNote({ error }) {
  if (!error) return null
  return (
    <div
      role="alert"
      className="rounded-lg border px-3.5 py-2.5 text-sm"
      style={{ borderColor: '#7f1d1d', background: '#450a0a55', color: '#fca5a5' }}
    >
      {String(error)}
    </div>
  )
}

/** The one-paragraph "what am I looking at" that opens every panel. */
export function Explainer({ children }) {
  return (
    <p className="max-w-3xl text-sm leading-relaxed text-[var(--text-dim)]">{children}</p>
  )
}

/**
 * A short aside for the thing a reader would otherwise get wrong — the caveat,
 * the gotcha, the "this number does not mean what you think". Deliberately
 * visually distinct from Explainer so it does not read as more prose.
 */
export function Note({ children, tone = 'accent' }) {
  const color = tone === 'warn' ? 'var(--neg)' : 'var(--accent)'
  return (
    <div
      className="rounded-lg border-l-2 bg-[var(--surface)] px-4 py-3 text-[13px] leading-relaxed text-[var(--text-dim)]"
      style={{ borderColor: color }}
    >
      {children}
    </div>
  )
}

export function Card({ title, action, children, className = '' }) {
  return (
    <div className={`rounded-xl border border-[var(--line)] bg-[var(--surface)] ${className}`}>
      {(title || action) && (
        <div className="flex items-center justify-between gap-3 border-b border-[var(--line-soft)] px-5 py-3">
          {title && <h3 className="eyebrow">{title}</h3>}
          {action}
        </div>
      )}
      <div className="p-5">{children}</div>
    </div>
  )
}

export function Toolbar({ children }) {
  // pb-5 reserves the strip the absolutely-placed Field hints render into.
  return <div className="flex flex-wrap items-end gap-3 pb-5">{children}</div>
}

/** Horizontal probability / contribution bars. */
export function Bars({ items, signed = false, format = (v) => `${(v * 100).toFixed(1)}%` }) {
  const max = Math.max(...items.map((d) => Math.abs(d.value)), 1e-9)
  return (
    <div className="flex flex-col gap-1.5">
      {items.map((d, i) => (
        <div key={i} className="flex items-center gap-3 text-sm">
          <span className="mono w-32 shrink-0 truncate text-right text-[var(--text-dim)]">
            {typeof d.label === 'string' ? d.label : JSON.stringify(d.label)}
          </span>
          <div className="h-4 flex-1 overflow-hidden rounded bg-[var(--surface-2)]">
            <div
              className="h-4 rounded transition-all duration-300"
              style={{
                width: `${(Math.abs(d.value) / max) * 100}%`,
                background: signed && d.value < 0 ? 'var(--neg)' : 'var(--pos)',
              }}
            />
          </div>
          <span className="mono w-16 shrink-0 text-[var(--text-mute)]">{format(d.value)}</span>
        </div>
      ))}
    </div>
  )
}

/** A single headline number with its meaning underneath. */
export function Metric({ label, value, note, tone }) {
  const color =
    tone === 'good' ? 'var(--ok)' : tone === 'bad' ? 'var(--neg)' : 'var(--text)'
  return (
    <div className="rounded-lg border border-[var(--line)] bg-[var(--surface-2)] px-4 py-3">
      <div className="text-[11px] text-[var(--text-mute)]">{label}</div>
      <div className="mono mt-1 text-2xl font-semibold" style={{ color }}>{value}</div>
      {note && <div className="mt-1 text-[11px] text-[var(--text-mute)]">{note}</div>}
    </div>
  )
}
