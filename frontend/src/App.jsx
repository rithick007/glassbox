import { useEffect, useState } from 'react'
import { api } from './api'
import { CircuitProvider } from './circuit'
import { useCircuit } from './circuitContext'
import HomePanel from './panels/HomePanel'
import PredictPanel from './panels/PredictPanel'
import LogitLensPanel from './panels/LogitLensPanel'
import AttentionPanel from './panels/AttentionPanel'
import PatchingPanel from './panels/PatchingPanel'
import AblationPanel from './panels/AblationPanel'
import FaithfulnessPanel from './panels/FaithfulnessPanel'
import SearchPanel from './panels/SearchPanel'
import SAEPanel from './panels/SAEPanel'
import SteeringPanel from './panels/SteeringPanel'
import AttributionPanel from './panels/AttributionPanel'
import AgentPanel from './panels/AgentPanel'

/**
 * The tool's structure teaches the method. Observe suggests explanations,
 * Intervene tests them, Measure says how much of the behaviour you caught, and
 * Automate hands the whole loop to an agent. Each group carries a one-line
 * gloss in the sidebar so the order reads as an argument rather than a menu.
 */
const GROUPS = [
  {
    name: 'Observe',
    hint: 'suggests explanations',
    panels: [
      { id: 'predict', label: 'Predict', title: 'What comes next?',
        lede: 'The one thing the model does: score every possible next word.' },
      { id: 'lens', label: 'Logit Lens', title: 'Watch the answer form',
        lede: 'Read the model’s half-finished guess at every layer, and see where it makes up its mind.' },
      { id: 'attention', label: 'Attention', title: 'Which words is it looking at?',
        lede: 'Every head’s attention pattern. Suggestive, but attention is not explanation — a head can look at a word and do nothing with it.' },
      { id: 'sae', label: 'Concepts', title: 'The activations, as human concepts',
        lede: 'Sparse autoencoders turn 768 uninterpretable numbers into thousands of named features.' },
    ],
  },
  {
    name: 'Intervene',
    hint: 'tests them',
    panels: [
      { id: 'patching', label: 'Patching', title: 'Which parts cause the answer?',
        lede: 'Swap one component’s activation in from a different prompt. If the answer moves, that component carried the information.' },
      { id: 'ablation', label: 'Ablation', title: 'Break it and see',
        lede: 'Delete components from a working run. What survives tells you what mattered — and what quietly took over.' },
      { id: 'steering', label: 'Steering', title: 'Turn a concept up',
        lede: 'Amplify one feature mid-generation and watch the text bend toward it.' },
    ],
  },
  {
    name: 'Measure',
    hint: 'says how much you caught',
    panels: [
      { id: 'faithfulness', label: 'Faithfulness', title: 'Is the circuit real?',
        lede: 'Keep your circuit, delete everything else, and score what survives. The scope control is this project’s finding.' },
      { id: 'search', label: 'Circuit Search', title: 'Search for faithfulness directly',
        lede: 'Instead of ranking components and hoping, build the circuit by measuring it at every step.' },
      { id: 'attribution', label: 'Why that word?', title: 'Trace one prediction',
        lede: 'Split the winning word’s score into exact per-component contributions — including the ones pushing against it.' },
    ],
  },
  {
    name: 'Automate',
    hint: 'hands it to an agent',
    panels: [
      { id: 'agent', label: 'Agent', title: 'An AI runs the investigation',
        lede: 'It hypothesises, measures, revises and commits — graded on prompts it never saw. Run it blind to see what survives without measurement.' },
    ],
  },
]

const ALL = GROUPS.flatMap((g) => g.panels)

function CircuitBadge() {
  const { heads, clear } = useCircuit()
  if (!heads.length) return null
  return (
    <div className="border-t border-[var(--line-soft)] px-4 py-3">
      <div className="eyebrow mb-2">Your circuit</div>
      <div className="flex flex-wrap gap-1">
        {heads.slice(0, 8).map(([l, h]) => (
          <span
            key={`${l}-${h}`}
            className="mono rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] text-[var(--accent)]"
          >
            L{l}H{h}
          </span>
        ))}
        {heads.length > 8 && (
          <span className="text-[10px] text-[var(--text-mute)]">+{heads.length - 8}</span>
        )}
      </div>
      <button
        type="button"
        onClick={clear}
        className="mt-2 text-[10px] text-[var(--text-mute)] hover:text-[var(--text-dim)]"
      >
        clear
      </button>
    </div>
  )
}

function Shell() {
  const [active, setActive] = useState('home')
  const [health, setHealth] = useState(null)
  const [steerPreset, setSteerPreset] = useState(null)
  const [navOpen, setNavOpen] = useState(false)

  useEffect(() => {
    api('health').then(setHealth).catch(() => setHealth({ error: true }))
  }, [])

  // Panels are tall; changing panel without resetting scroll strands the reader
  // in the middle of content they have not seen the top of.
  useEffect(() => {
    document.getElementById('main')?.scrollTo({ top: 0 })
  }, [active])

  const pickFeature = (layer, feature) => {
    setSteerPreset({ layer, feature })
    setActive('steering')
  }

  const navigate = (panel) => {
    setActive(panel)
    setNavOpen(false)
  }

  const current = ALL.find((p) => p.id === active)

  return (
    <div className="grain flex h-[100dvh] flex-col overflow-hidden md:flex-row">
      {/* ---- Sidebar ---- */}
      <aside className="flex w-full shrink-0 flex-col border-b border-[var(--line)] bg-[var(--surface)] md:w-60 md:border-b-0 md:border-r">
        <div className="flex items-center justify-between">
          <button
            type="button"
            onClick={() => navigate('home')}
            className="flex items-center gap-2.5 px-4 py-4 text-left md:py-5"
          >
            <span
              className="grid h-7 w-7 place-items-center rounded-md text-[13px] font-bold text-black"
              style={{ background: 'var(--accent)' }}
            >
              G
            </span>
            <span>
              <span className="block text-sm font-semibold leading-none text-[var(--text)]">
                Glass Box
              </span>
              <span className="mt-1 block text-[10px] leading-none text-[var(--text-mute)]">
                anatomy of a thought
              </span>
            </span>
          </button>
          <button
            type="button"
            aria-controls="primary-navigation"
            aria-expanded={navOpen}
            aria-label={navOpen ? 'Close navigation' : 'Open navigation'}
            onClick={() => setNavOpen((open) => !open)}
            className="mr-3 grid h-10 w-10 place-items-center rounded-md border border-[var(--line)] text-xl text-[var(--text-dim)] md:hidden"
          >
            {navOpen ? '×' : '☰'}
          </button>
        </div>

        <nav
          id="primary-navigation"
          className={`${navOpen ? 'block' : 'hidden'} max-h-[62dvh] overflow-y-auto px-2.5 pb-4 md:block md:max-h-none md:flex-1`}
        >
          {GROUPS.map((g) => (
            <div key={g.name} className="mb-5">
              <div className="mb-1.5 px-2">
                <div className="eyebrow">{g.name}</div>
                <div className="mt-0.5 text-[10px] leading-tight text-[var(--text-mute)]">
                  {g.hint}
                </div>
              </div>
              {g.panels.map((p) => (
                <button
                  type="button"
                  key={p.id}
                  onClick={() => navigate(p.id)}
                  className={`block w-full rounded-md px-2 py-1.5 text-left text-[13px] transition-colors ${
                    active === p.id
                      ? 'bg-[var(--accent-soft)] font-medium text-[var(--accent)]'
                      : 'text-[var(--text-dim)] hover:bg-[var(--surface-2)] hover:text-[var(--text)]'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="hidden md:block"><CircuitBadge /></div>

        <div className="hidden border-t border-[var(--line-soft)] px-4 py-3 text-[10px] md:block">
          {health?.error ? (
            <span style={{ color: 'var(--neg)' }}>backend offline</span>
          ) : health ? (
            <span className="mono text-[var(--text-mute)]">
              {health.model} · {health.device}
            </span>
          ) : (
            <span className="text-[var(--text-mute)]">connecting…</span>
          )}
        </div>
      </aside>

      {/* ---- Main ---- */}
      <main id="main" className="relative min-h-0 min-w-0 flex-1 overflow-y-auto">
        <div className="px-4 py-5 sm:px-6 md:px-8 md:py-7 lg:px-12">
          {active === 'home' ? (
            <HomePanel onNavigate={navigate} health={health} />
          ) : (
            <div className="mx-auto max-w-5xl">
              <header className="rise mb-7 border-b border-[var(--line-soft)] pb-6">
                <div className="eyebrow mb-2">
                  {GROUPS.find((g) => g.panels.some((p) => p.id === active))?.name}
                </div>
                <h1 className="display text-3xl">{current?.title}</h1>
                {current?.lede && (
                  <p className="mt-3 max-w-2xl text-[15px] leading-relaxed text-[var(--text-dim)]">
                    {current.lede}
                  </p>
                )}
              </header>

              <div className="fade pb-20">
                {active === 'predict' && <PredictPanel />}
                {active === 'lens' && <LogitLensPanel />}
                {active === 'attention' && <AttentionPanel />}
                {active === 'sae' && <SAEPanel onPickFeature={pickFeature} />}
                {active === 'patching' && <PatchingPanel />}
                {active === 'ablation' && <AblationPanel />}
                {active === 'steering' && (
                  <SteeringPanel key={JSON.stringify(steerPreset)} preset={steerPreset} />
                )}
                {active === 'faithfulness' && <FaithfulnessPanel />}
                {active === 'search' && <SearchPanel />}
                {active === 'attribution' && <AttributionPanel />}
                {active === 'agent' && <AgentPanel />}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  )
}

export default function App() {
  return (
    <CircuitProvider>
      <Shell />
    </CircuitProvider>
  )
}
