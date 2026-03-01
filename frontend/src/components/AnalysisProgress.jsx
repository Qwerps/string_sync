import { useEffect, useRef, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'

/**
 * Timed progress simulation for the analysis pipeline.
 *
 * Stages match the real inference.py steps (pyin 40 % of total time is
 * the bottleneck; feature extraction and DTW follow).  The bar slows to
 * a crawl at 92 % and waits there until the parent signals `done`, then
 * snaps to 100 %.
 */
const STAGES = [
  { label: 'Loading audio…',            target: 5,  ms: 400  },
  { label: 'Running pitch analysis…',   target: 42, ms: 8000 },
  { label: 'Detecting note onsets…',    target: 55, ms: 3000 },
  { label: 'Parsing score…',            target: 63, ms: 1500 },
  { label: 'Aligning to score (DTW)…',  target: 74, ms: 2500 },
  { label: 'Extracting features…',      target: 84, ms: 2000 },
  { label: 'Running neural network…',   target: 90, ms: 1500 },
  { label: 'Computing results…',        target: 92, ms: 800  },
  // bar idles at 92 % until done=true
]

export default function AnalysisProgress({ done }) {
  const [pct, setPct]         = useState(0)
  const [stageIdx, setStageIdx] = useState(0)
  const [label, setLabel]     = useState(STAGES[0].label)
  const timerRef              = useRef(null)

  // --- advance through STAGES -------------------------------------------------
  useEffect(() => {
    let cancelled = false
    let si = 0

    const advance = () => {
      if (cancelled || si >= STAGES.length) return
      const { label: lbl, target, ms } = STAGES[si]

      setLabel(lbl)
      setStageIdx(si)

      const startPct   = si === 0 ? 0 : STAGES[si - 1].target
      const delta      = target - startPct
      const steps      = 30                        // animation sub-steps
      const stepMs     = ms / steps
      let   stepsDone  = 0

      const tick = () => {
        if (cancelled) return
        stepsDone++
        const progress = startPct + delta * (stepsDone / steps)
        setPct(progress)
        if (stepsDone < steps) {
          timerRef.current = setTimeout(tick, stepMs)
        } else {
          si++
          timerRef.current = setTimeout(advance, 100)
        }
      }
      timerRef.current = setTimeout(tick, stepMs)
    }

    advance()
    return () => {
      cancelled = true
      clearTimeout(timerRef.current)
    }
  }, [])                                           // run once on mount

  // --- snap to 100 % when done -----------------------------------------------
  useEffect(() => {
    if (!done) return
    clearTimeout(timerRef.current)
    setLabel('Analysis complete!')
    setPct(100)
  }, [done])

  const displayPct = Math.round(pct)

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      className="flex flex-col gap-5"
    >
      {/* Animated waveform icon */}
      <div className="flex items-center justify-center gap-0.5 h-12">
        {[0.6, 1, 1.4, 1, 0.6, 0.8, 1.2, 0.9, 0.6].map((h, i) => (
          <motion.div
            key={i}
            className="w-1.5 rounded-full bg-gradient-to-t from-violet-600 to-cyan-400"
            animate={{ scaleY: [h * 0.4, h, h * 0.4] }}
            transition={{
              duration: 0.8 + i * 0.05,
              repeat: Infinity,
              ease: 'easeInOut',
              delay: i * 0.08,
            }}
            style={{ height: 36, originY: 1 }}
          />
        ))}
      </div>

      {/* Stage label */}
      <div className="text-center">
        <AnimatePresence mode="wait">
          <motion.p
            key={label}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.25 }}
            className="text-sm font-semibold text-gray-700"
          >
            {label}
          </motion.p>
        </AnimatePresence>
      </div>

      {/* Progress bar */}
      <div className="space-y-1.5">
        <div className="relative h-2.5 bg-gray-200 rounded-full overflow-hidden">
          <motion.div
            className="absolute inset-y-0 left-0 rounded-full
                       bg-gradient-to-r from-violet-600 via-fuchsia-500 to-cyan-400"
            animate={{ width: `${pct}%` }}
            transition={{ ease: 'easeOut', duration: 0.4 }}
          />
          {/* shimmer overlay */}
          <motion.div
            className="absolute inset-y-0 w-16 bg-white/30 skew-x-[-20deg]"
            animate={{ x: ['-64px', '110%'] }}
            transition={{ repeat: Infinity, duration: 1.5, ease: 'linear', repeatDelay: 0.5 }}
          />
        </div>

        <div className="flex justify-between items-center text-xs text-gray-400 font-medium">
          <span>Analyzing…</span>
          <motion.span
            key={displayPct}
            initial={{ opacity: 0, scale: 0.8 }}
            animate={{ opacity: 1, scale: 1 }}
            className="font-bold text-violet-600"
          >
            {displayPct}%
          </motion.span>
        </div>
      </div>

      {/* Stage dots */}
      <div className="flex justify-center gap-1.5">
        {STAGES.map((_, i) => (
          <motion.div
            key={i}
            className="rounded-full"
            animate={{
              width:  i <= stageIdx ? 14 : 6,
              height: 6,
              backgroundColor:
                i < stageIdx  ? '#7c3aed' :
                i === stageIdx ? '#06b6d4' : '#e5e7eb',
            }}
            transition={{ duration: 0.3 }}
          />
        ))}
      </div>

      <p className="text-center text-xs text-gray-400">
        This may take up to 2 minutes for longer recordings.
      </p>
    </motion.div>
  )
}
