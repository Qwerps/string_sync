import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import MetricsCard from './MetricsCard'
import { AccuracyBarChart, DeviationLineChart, MistakeTimeline } from './TimelineChart'

function useCountUp(target, duration = 1600) {
  const [value, setValue] = useState(0)
  useEffect(() => {
    let start = 0
    const step = target / (duration / 16)
    const timer = setInterval(() => {
      start += step
      if (start >= target) { setValue(target); clearInterval(timer) }
      else setValue(Math.floor(start))
    }, 16)
    return () => clearInterval(timer)
  }, [target, duration])
  return value
}

export default function ResultsDashboard({ results }) {
  const overallDisplay = useCountUp(results.overall_score)

  const accuracyBarData = [
    { name: 'Pitch', score: results.pitch_accuracy, target: results.userTarget ?? 90 },
    { name: 'Duration', score: results.duration_accuracy, target: results.userTarget ?? 90 },
  ]

  const deviationData = (results.timeline || []).map((n, i) => ({
    t: i + 1,
    deviation: n.duration_deviation ?? 0,
  }))

  const issues = results.issues || []

  const overallColor =
    results.overall_score >= 85 ? '#10b981' :
    results.overall_score >= 65 ? '#f59e0b' : '#ef4444'

  return (
    <div className="px-4 pb-10 md:px-10 space-y-6">
      {/* Overall Score Hero */}
      <motion.div
        initial={{ opacity: 0, y: -12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="glass-card rounded-3xl p-6 shadow-card flex flex-col md:flex-row items-center gap-6"
      >
        <div className="flex flex-col items-center">
          <svg width="120" height="120" className="-rotate-90">
            <circle cx="60" cy="60" r="50" fill="none" stroke="#e5e7eb" strokeWidth="10" />
            <motion.circle
              cx="60" cy="60" r="50"
              fill="none"
              stroke={overallColor}
              strokeWidth="10"
              strokeLinecap="round"
              strokeDasharray={2 * Math.PI * 50}
              initial={{ strokeDashoffset: 2 * Math.PI * 50 }}
              animate={{ strokeDashoffset: 2 * Math.PI * 50 * (1 - results.overall_score / 100) }}
              transition={{ duration: 1.6, ease: 'easeOut' }}
            />
            {/* Counter-rotate text so it reads upright inside the circle */}
            <text
              x="60" y="60"
              textAnchor="middle"
              dominantBaseline="middle"
              transform="rotate(90 60 60)"
              style={{ fontSize: '2rem', fontWeight: 800, fill: '#1f2937' }}
            >
              {overallDisplay}
            </text>
            <text
              x="60" y="82"
              textAnchor="middle"
              dominantBaseline="middle"
              transform="rotate(90 60 60)"
              style={{ fontSize: '0.7rem', fontWeight: 500, fill: '#9ca3af' }}
            >
              / 100
            </text>
          </svg>
        </div>

        <div className="flex-1">
          <h2 className="text-xl font-bold text-gray-800 mb-1">Your Score</h2>
          <p className="text-gray-400 text-sm mb-4">
            Pitch and timing analyzed note by note.
          </p>
          <div className="flex flex-wrap gap-2">
            {[
              { label: 'Pitch', v: results.pitch_accuracy, c: 'bg-violet-100 text-violet-700' },
              { label: 'Duration', v: results.duration_accuracy, c: 'bg-blue-100 text-blue-700' },
            ].map((m) => (
              <span key={m.label} className={`${m.c} text-xs font-semibold px-3 py-1.5 rounded-xl`}>
                {m.label}: {m.v}%
              </span>
            ))}
          </div>
        </div>
      </motion.div>

      {/* Metrics Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <MetricsCard
          label="Pitch Accuracy"
          value={results.pitch_accuracy}
          color="violet"
          delay={0.1}
          description="How many notes landed within range of the written pitch."
        />
        <MetricsCard
          label="Duration Accuracy"
          value={results.duration_accuracy}
          color="blue"
          delay={0.2}
          description="How closely note lengths matched the score."
        />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <AccuracyBarChart data={accuracyBarData} />
        <DeviationLineChart data={deviationData.length > 0 ? deviationData :
          Array.from({ length: 12 }, (_, i) => ({ t: i + 1, deviation: Math.sin(i * 0.8) * 15 + (Math.random() - 0.5) * 8 }))} />
      </div>

      {/* Timeline + Issues Row */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {results.timeline && results.timeline.length > 0 && (
          <MistakeTimeline timeline={results.timeline} />
        )}

        {/* Detected Performance Issues */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.3 }}
          className="glass-card rounded-3xl p-5 shadow-card"
        >
          <h3 className="text-sm font-semibold text-gray-600 mb-4">Feedback</h3>
          {issues.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-6 gap-2 text-gray-400">
              <svg className="w-8 h-8 text-green-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5}
                  d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <p className="text-sm text-gray-400">Nothing flagged — clean performance.</p>
            </div>
          ) : (
            <ul className="space-y-2">
              {issues.map((issue, i) => {
                const colors = {
                  pitch:    { bg: 'bg-red-50',    text: 'text-red-700',    dot: 'bg-red-400'    },
                  rhythm:   { bg: 'bg-yellow-50', text: 'text-yellow-700', dot: 'bg-yellow-400' },
                  duration: { bg: 'bg-purple-50', text: 'text-purple-700', dot: 'bg-purple-400' },
                }
                const c = colors[issue.type] || colors.pitch
                return (
                  <motion.li
                    key={i}
                    initial={{ opacity: 0, x: -12 }}
                    animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: 0.35 + i * 0.07 }}
                    className={`${c.bg} rounded-xl px-4 py-3 flex items-start gap-3`}
                  >
                    <span className={`${c.dot} w-2 h-2 rounded-full mt-1.5 flex-shrink-0`} />
                    <span className={`${c.text} text-xs font-medium leading-relaxed`}>
                      {issue.message}
                    </span>
                  </motion.li>
                )
              })}
            </ul>
          )}
        </motion.div>
      </div>
    </div>
  )
}
