import {
  ComposedChart,
  Bar,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
  Brush,
} from 'recharts'
import { motion } from 'framer-motion'

const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null
  return (
    <div className="bg-white rounded-2xl shadow-card p-3 border border-gray-100 text-xs">
      <p className="font-semibold text-gray-700 mb-1">{label}</p>
      {payload.map((p) => (
        <p key={p.name} style={{ color: p.color }} className="font-medium">
          {p.name}: {typeof p.value === 'number' ? p.value.toFixed(2) : p.value}
        </p>
      ))}
    </div>
  )
}

export function AccuracyBarChart({ data }) {
  return (
    <motion.div
      initial={{ opacity: 0, x: -20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.6 }}
      className="glass-card rounded-3xl p-5 shadow-card"
    >
      <h3 className="text-sm font-bold text-gray-700 mb-4">Accuracy Overview</h3>
      <ResponsiveContainer width="100%" height={220}>
        <ComposedChart data={data} margin={{ top: 5, right: 20, left: 0, bottom: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="name"
            tick={{ fontSize: 11, fill: '#6b7280', fontWeight: 500 }}
            interval={0}
          />
          <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: '#6b7280' }} unit="%" />
          <Tooltip content={<CustomTooltip />} />
          <Legend
            wrapperStyle={{ fontSize: 11, paddingTop: 8 }}
            formatter={(v) => <span style={{ color: '#374151' }}>{v}</span>}
          />
          <Bar dataKey="score" name="Your Score" fill="#a78bfa" radius={[6, 6, 0, 0]} barSize={48} />
          <Bar dataKey="target" name="Target" fill="#38bdf8" radius={[6, 6, 0, 0]} barSize={48} />
        </ComposedChart>
      </ResponsiveContainer>
    </motion.div>
  )
}

export function DeviationLineChart({ data }) {
  // Compute a sensible Y domain by clamping to the 95th percentile
  // so a single extreme outlier doesn't flatten the rest of the chart.
  const sorted = [...data.map((d) => d.deviation)].sort((a, b) => a - b)
  const p05 = sorted[Math.floor(sorted.length * 0.05)] ?? -100
  const p95 = sorted[Math.floor(sorted.length * 0.95)] ?? 100
  const pad = Math.max(Math.abs(p95 - p05) * 0.15, 10)
  const yMin = Math.floor(p05 - pad)
  const yMax = Math.ceil(p95 + pad)

  return (
    <motion.div
      initial={{ opacity: 0, x: 20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.6, delay: 0.1 }}
      className="glass-card rounded-3xl p-5 shadow-card"
    >
      <h3 className="text-sm font-bold text-gray-700 mb-1">Deviation from Expected Note Duration</h3>
      <p className="text-xs text-gray-400 mb-3">Drag the slider below to zoom into a section. Extreme outliers are clipped.</p>
      <ResponsiveContainer width="100%" height={260}>
        <ComposedChart data={data} margin={{ top: 5, right: 35, left: 5, bottom: 15 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="t"
            tick={{ fontSize: 10, fill: '#6b7280' }}
            label={{ value: 'Note Index', position: 'insideBottom', offset: -8, fontSize: 10, fill: '#9ca3af' }}
          />
          <YAxis
            domain={[yMin, yMax]}
            tick={{ fontSize: 10, fill: '#6b7280' }}
            unit="%"
            width={52}
          />
          <Tooltip
            content={<CustomTooltip />}
            formatter={(value) => [`${value.toFixed(1)}%`, 'Duration Deviation']}
          />
          <ReferenceLine y={0} stroke="#d1d5db" strokeDasharray="4 2" />
          <Line
            type="monotone"
            dataKey="deviation"
            name="Duration Dev %"
            stroke="#38bdf8"
            strokeWidth={2}
            dot={{ r: 2.5, fill: '#38bdf8', stroke: '#fff', strokeWidth: 1.5 }}
            activeDot={{ r: 5 }}
            isAnimationActive={false}
          />
          <Brush
            dataKey="t"
            height={22}
            stroke="#a78bfa"
            fill="#f5f3ff"
            travellerWidth={8}
            tickFormatter={(v) => v}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </motion.div>
  )
}

export function MistakeTimeline({ timeline }) {
  const colorMap = {
    pitch: '#ef4444',
    rhythm: '#f59e0b',
    duration: '#8b5cf6',
    correct: '#10b981',
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.6, delay: 0.2 }}
      className="glass-card rounded-3xl p-5 shadow-card"
    >
      <h3 className="text-sm font-bold text-gray-700 mb-3">Note-by-Note Timeline</h3>
      <div className="flex gap-4 mb-3 flex-wrap">
        {[['correct', 'Correct'], ['pitch', 'Pitch Error'], ['rhythm', 'Rhythm Error'], ['duration', 'Duration Error']].map(([key, label]) => (
          <span key={key} className="flex items-center gap-1.5 text-xs text-gray-600">
            <span
              className="inline-block w-3 h-3 rounded-full"
              style={{ backgroundColor: colorMap[key] }}
            />
            {label}
          </span>
        ))}
      </div>
      <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto pr-1">
        {timeline.map((note, i) => (
          <motion.div
            key={i}
            initial={{ scale: 0 }}
            animate={{ scale: 1 }}
            transition={{ delay: i * 0.01, duration: 0.2 }}
            title={`Note ${i + 1}: ${note.error_type || 'correct'}${note.pitch ? ` — ${note.pitch}` : ''}`}
            className="w-5 h-5 rounded-md cursor-pointer hover:scale-125 transition-transform"
            style={{ backgroundColor: colorMap[note.error_type] || colorMap.correct }}
          />
        ))}
      </div>
    </motion.div>
  )
}
