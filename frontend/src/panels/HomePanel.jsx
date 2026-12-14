/**
 * HomePanel — the landing screen.
 *
 * Written for someone who has never heard of mechanistic interpretability.
 * The constraint that shaped it: short. A wall of explanation is the same as no
 * explanation, because nobody reads it. So the page carries one sentence of
 * pitch, one illustration of the thing being studied, three numbers that are
 * the actual finding, and a three-step path through the tool. Everything else
 * lives in the panels themselves, where it has context.
 */

import { useEffect, useState } from 'react'
import ModelMap from '../components/ModelMap'
import Anatomy from '../components/Anatomy'

/* A slow, non-random walk over the model map so the hero has life without
   implying a real measurement. Seeded by index, not Math.random, so it looks
   deliberate rather than noisy. */
function useDemoScores(nLayers, nHeads, active) {
  const [scores, setScores] = useState({})
  useEffect(() => {
    if (!active) return
    let step = 0
    const tick = () => {
      const next = {}
      for (let l = 0; l < nLayers; l++) {
        for (let h = 0; h < nHeads; h++) {
          const depth = l / nLayers
          const phase = Math.sin(step / 9 + l * 0.55 + h * 0.31)
          const v = phase * depth * depth
          if (Math.abs(v) > 0.12) next[`L${l}H${h}`] = v
        }
        const m = Math.cos(step / 11 + l * 0.7) * (0.25 + (l / nLayers) * 0.5)
        if (Math.abs(m) > 0.15) next[`L${l}MLP`] = m
      }
      setScores(next)
      step += 1
    }
    tick()
    const id = setInterval(tick, 900)
    return () => clearInterval(id)
  }, [nLayers, nHeads, active])
  return scores
}

function Stat({ value, label, note, tone }) {
  return (
    <div className="rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5">
      <div
        className="display text-4xl"
        style={{ color: tone === 'accent' ? 'var(--accent)' : 'var(--text)' }}
      >
        {value}
      </div>
      <div className="mt-2 text-sm font-medium text-[var(--text)]">{label}</div>
      <div className="mt-1 text-xs leading-relaxed text-[var(--text-mute)]">{note}</div>
    </div>
  )
}

function Step({ n, title, body, onGo, cta }) {
  return (
    <div className="group relative rounded-xl border border-[var(--line)] bg-[var(--surface)] p-5 transition-colors hover:border-[var(--accent-line)]">
      <div className="eyebrow mb-3">Step {n}</div>
      <h3 className="text-base font-semibold text-[var(--text)]">{title}</h3>
      <p className="mt-1.5 text-sm leading-relaxed text-[var(--text-dim)]">{body}</p>
      <button
        type="button"
        onClick={onGo}
        className="mt-4 text-sm font-medium text-[var(--accent)] transition-transform group-hover:translate-x-0.5"
      >
        {cta} →
      </button>
    </div>
  )
}

export default function HomePanel({ onNavigate, health }) {
  const nLayers = health?.n_layers ?? 12
  const nHeads = health?.n_heads ?? 12
  const scores = useDemoScores(nLayers, nHeads, !health?.error)

  return (
    <div className="mx-auto flex max-w-5xl flex-col gap-12 pb-16 sm:gap-16 sm:pb-20">
      {/* ---- Hero ---- */}
      <section className="rise grid items-center gap-10 pt-6 lg:grid-cols-[1.1fr_1fr]">
        <div>
          <div className="eyebrow mb-4">Mechanistic interpretability</div>
          <h1 className="display text-4xl sm:text-6xl">
            Watch a language model{' '}
            <br />
            <span style={{ color: 'var(--accent)' }}>think.</span>
          </h1>
          <p className="mt-5 max-w-lg text-[15px] leading-relaxed text-[var(--text-dim)]">
            Explore how GPT-2 predicts its next token. Inspect the model’s intermediate
            outputs, change selected activations, and measure how the prediction responds.
          </p>

          <div className="mt-7 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => onNavigate('predict')}
              className="rounded-lg bg-[var(--accent)] px-5 py-2.5 text-sm font-semibold text-black transition-opacity hover:opacity-90"
            >
              Start exploring
            </button>
            <button
              type="button"
              onClick={() => onNavigate('faithfulness')}
              className="rounded-lg border border-[var(--line)] px-5 py-2.5 text-sm font-medium text-[var(--text-dim)] transition-colors hover:border-[var(--accent-line)] hover:text-[var(--text)]"
            >
              See the finding
            </button>
          </div>

          <div className="mt-6 flex items-center gap-2 text-xs text-[var(--text-mute)]">
            <span
              className="h-1.5 w-1.5 rounded-full"
              style={{ background: health?.error ? 'var(--neg)' : 'var(--ok)' }}
            />
            {health?.error ? (
              <span>backend offline — run <code className="mono">uvicorn glassbox.api.app:app</code></span>
            ) : health ? (
              <span className="mono">
                {health.model} · {health.device} · {health.n_layers} layers × {health.n_heads} heads
              </span>
            ) : (
              <span>connecting…</span>
            )}
          </div>
        </div>

        {/* Illustrative animation. Measurements appear in the experiment panels. */}
        <div className="relative rounded-2xl border border-[var(--line)] bg-[var(--surface)] p-5">
          <div className="absolute inset-x-0 top-0 h-px overflow-hidden">
            <div
              className="sweep h-px w-1/4"
              style={{ background: 'linear-gradient(90deg, transparent, var(--accent), transparent)' }}
            />
          </div>
          <div className="eyebrow mb-4">Inside the model</div>
          <ModelMap
            nLayers={nLayers}
            nHeads={nHeads}
            scores={scores}
            height={260}
            caption="Illustrative animation. Squares represent attention heads, and the wider block in each layer represents its MLP."
          />
        </div>
      </section>

      {/* ---- The finding ---- */}
      <section className="fade">
        <div className="eyebrow mb-3">What we found</div>
        <h2 className="display max-w-2xl text-2xl sm:text-3xl">
          Ablation scope changes how much a circuit appears to explain.
        </h2>
        <p className="mt-4 max-w-2xl text-[15px] leading-relaxed text-[var(--text-dim)]">
          To test a circuit, ablate components outside it and see how much of the behaviour survives.
          In our 64-pair GPT-2 name-copying experiment, expanding the ablation scope from other attention
          heads to attention heads and MLPs dropped the same circuit’s sufficiency from 1.07 to 0.01.
        </p>

        <div className="mt-7 grid gap-4 sm:grid-cols-3">
          <Stat
            value="1.07"
            label="Delete other heads"
            note="Sufficiency for the three IOI name-mover heads with MLPs left intact."
          />
          <Stat
            value="0.01"
            label="Delete heads and MLPs"
            note="Sufficiency for the same circuit on the same prompts."
            tone="accent"
          />
          <Stat
            value="24 / 24"
            label="Configurations changed"
            note="All changed by more than 0.2. Twenty fell and four negative scores moved toward zero."
          />
        </div>
      </section>

      {/* ---- Anatomy: what the thing we are studying actually is ---- */}
      <section className="fade">
        <div className="eyebrow mb-3">What is inside</div>
        <h2 className="display max-w-2xl text-2xl sm:text-3xl">
          A transformer, opened up.
        </h2>
        <p className="mt-4 max-w-2xl text-[15px] leading-relaxed text-[var(--text-dim)]">
          Twelve near-identical layers stacked on a shared workspace. Attention moves
          information between words; MLPs think about one word at a time. Hover a part to
          see what it does and which tool in this app reaches it.
        </p>
        <div className="mt-7 rounded-2xl border border-[var(--line)] bg-[var(--surface)] p-6">
          <Anatomy />
        </div>
      </section>

      {/* ---- How to use it ---- */}
      <section className="fade">
        <div className="eyebrow mb-3">How this tool works</div>
        <h2 className="display max-w-2xl text-2xl sm:text-3xl">
          Observe, intervene, measure.
        </h2>
        <p className="mt-4 max-w-2xl text-[15px] leading-relaxed text-[var(--text-dim)]">
          The order matters. Looking at a network suggests explanations; only breaking it
          tests them; only measuring tells you how much of the behaviour you actually caught.
        </p>

        <div className="mt-7 grid gap-4 md:grid-cols-3">
          <Step
            n="1"
            title="Observe"
            body="Watch the answer form layer by layer, and see which components wrote it. Suggestive, but correlation only."
            cta="Open the logit lens"
            onGo={() => onNavigate('lens')}
          />
          <Step
            n="2"
            title="Intervene"
            body="Swap one component’s activation from a different prompt and measure the effect on the next-token prediction."
            cta="Try patching"
            onGo={() => onNavigate('patching')}
          />
          <Step
            n="3"
            title="Measure"
            body="Keep your circuit, delete the rest, and score what survives — under a scope you choose and can see."
            cta="Score a circuit"
            onGo={() => onNavigate('faithfulness')}
          />
        </div>
      </section>

      {/* ---- Agent ---- */}
      <section className="fade rounded-2xl border border-[var(--line)] bg-gradient-to-br from-[var(--surface)] to-[var(--bg)] p-8">
        <div className="eyebrow mb-3">And then</div>
        <h2 className="display max-w-xl text-2xl">Let an AI do the investigating.</h2>
        <p className="mt-3 max-w-xl text-[15px] leading-relaxed text-[var(--text-dim)]">
          The Agent panel hands the whole loop to a language model: it forms a hypothesis,
          runs experiments, reads the numbers and commits to an answer — graded on prompts
          it never saw. Run it blind, with the measuring tools removed, and watch how much
          of its confident explanation survives.
        </p>
        <button
          onClick={() => onNavigate('agent')}
          className="mt-5 text-sm font-medium text-[var(--accent)]"
        >
          Watch the agent work →
        </button>
      </section>
    </div>
  )
}
