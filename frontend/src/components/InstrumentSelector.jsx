const INSTRUMENTS = [
  { value: 'violin', label: 'Violin', emoji: '🎻' },
  { value: 'viola', label: 'Viola', emoji: '🎻' },
  { value: 'cello', label: 'Cello', emoji: '🎸' },
  { value: 'double_bass', label: 'Double Bass', emoji: '🎸' },
]

export default function InstrumentSelector({ value, onChange }) {
  return (
    <div className="flex flex-col gap-2">
      <label className="text-sm font-semibold text-gray-600 uppercase tracking-wider">
        Instrument
      </label>
      <div className="relative">
        <select
          value={value}
          onChange={(e) => onChange(e.target.value)}
          className="w-full appearance-none rounded-2xl border-2 border-gray-200 bg-white
                     bg-opacity-80 px-4 py-3.5 pr-10 text-sm font-medium text-gray-800
                     focus:outline-none focus:border-violet-500 transition-colors cursor-pointer"
        >
          {INSTRUMENTS.map((inst) => (
            <option key={inst.value} value={inst.value}>
              {inst.emoji}  {inst.label}
            </option>
          ))}
        </select>
        <div className="pointer-events-none absolute inset-y-0 right-3 flex items-center">
          <svg className="w-5 h-5 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
          </svg>
        </div>
      </div>
    </div>
  )
}
