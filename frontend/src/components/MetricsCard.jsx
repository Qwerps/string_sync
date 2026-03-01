import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'

function useCountUp(target, duration = 1400) {
  const [value, setValue] = useState(0)
  useEffect(() => {
    let start = 0
    const step = target / (duration / 16)
    const timer = setInterval(() => {
      start += step
      if (start >= target) {
        setValue(target)
        clearInterval(timer)
      } else {
        setValue(Math.floor(start))
      }
    }, 16)
    return () => clearInterval(timer)
  }, [target, duration])
  return value
}

function CircleProgress({ value, color, size = 80 }) {
  const radius = (size - 10) / 2
  const circumference = 2 * Math.PI * radius
  const offset = circumference - (value / 100) * circumference

  return (
    <svg width={size} height={size} className="-rotate-90">
      <circle
        cx={size / 2}
        cy={size / 2}
        r={radius}
        fill="none"
        stroke="#e5e7eb"
        strokeWidth="6"
      />
      <motion.circle
        cx={size / 2}
        cy={size / 2}
        r={radius}
        fill="none"
        stroke={color}
        strokeWidth="6"
        strokeLinecap="round"
        strokeDasharray={circumference}
        initial={{ strokeDashoffset: circumference }}
        animate={{ strokeDashoffset: offset }}
        transition={{ duration: 1.4, ease: 'easeOut' }}
      />
    </svg>
  )
}

export default function MetricsCard({ label, value, unit = '%', color, description, delay = 0 }) {
  const displayed = useCountUp(value)

  const colorMap = {
    violet: { stroke: '#7c3aed', bg: 'bg-violet-50', text: 'text-violet-700', badge: 'bg-violet-100' },
    cyan:   { stroke: '#06b6d4', bg: 'bg-cyan-50',   text: 'text-cyan-700',   badge: 'bg-cyan-100'   },
    blue:   { stroke: '#3b82f6', bg: 'bg-blue-50',   text: 'text-blue-700',   badge: 'bg-blue-100'   },
    green:  { stroke: '#10b981', bg: 'bg-green-50',  text: 'text-green-700',  badge: 'bg-green-100'  },
  }
  const c = colorMap[color] || colorMap.violet

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay, duration: 0.5 }}
      className={`glass-card rounded-3xl p-5 flex flex-col gap-3 shadow-card`}
    >
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <CircleProgress value={value} color={c.stroke} size={64} />
          <div>
            <p className="text-2xl font-extrabold text-gray-800">
              {displayed}
              <span className="text-base font-semibold text-gray-400">{unit}</span>
            </p>
            <p className="text-xs font-semibold text-gray-500 mt-0.5">{label}</p>
          </div>
        </div>
        <span className={`${c.badge} ${c.text} text-xs font-bold px-2.5 py-1 rounded-xl`}>
          {value >= 90 ? 'Excellent' : value >= 75 ? 'Good' : value >= 60 ? 'Fair' : 'Needs Work'}
        </span>
      </div>
      {description && (
        <p className="text-xs text-gray-400 border-t border-gray-100 pt-2">{description}</p>
      )}
    </motion.div>
  )
}
