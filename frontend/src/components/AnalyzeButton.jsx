import { motion } from 'framer-motion'

export default function AnalyzeButton({ disabled, loading, onClick }) {
  return (
    <motion.button
      onClick={onClick}
      disabled={disabled || loading}
      whileHover={!disabled && !loading ? { scale: 1.03, y: -1 } : {}}
      whileTap={!disabled && !loading ? { scale: 0.97 } : {}}
      className={`w-full py-4 rounded-2xl font-semibold text-base transition-all
        shadow-lg flex items-center justify-center gap-3
        ${disabled || loading
          ? 'bg-gray-200 text-gray-400 cursor-not-allowed shadow-none'
          : 'bg-gradient-to-r from-violet-600 to-cyan-500 text-white hover:shadow-[0_8px_32px_rgba(124,58,237,0.4)] cursor-pointer'
        }`}
    >
      {loading ? (
        <>
          <svg
            className="animate-spin h-5 w-5 text-white"
            xmlns="http://www.w3.org/2000/svg"
            fill="none"
            viewBox="0 0 24 24"
          >
            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
            <path
              className="opacity-75"
              fill="currentColor"
              d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
            />
          </svg>
          <span>Analysing Performance…</span>
        </>
      ) : (
        <>
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M9 19V6l12-3v13M9 19c0 1.105-1.343 2-3 2s-3-.895-3-2 
                 1.343-2 3-2 3 .895 3 2zm12-3c0 1.105-1.343 2-3 2s-3-.895-3-2 
                 1.343-2 3-2 3 .895 3 2zM9 10l12-3" />
          </svg>
          <span>Analyze</span>
        </>
      )}
    </motion.button>
  )
}
