import { motion } from 'framer-motion'

function MusicNoteIcon({ className }) {
  return (
    <svg
      className={className}
      viewBox="0 0 24 24"
      fill="currentColor"
      xmlns="http://www.w3.org/2000/svg"
    >
      <path d="M9 3v10.55A4 4 0 1 0 11 17V7h4V3H9z" />
    </svg>
  )
}

export default function Header({ onReset, showBack }) {
  return (
    <header className="flex items-center justify-between px-6 py-4 md:px-10">
      <motion.button
        onClick={onReset}
        className="flex items-center gap-2 cursor-pointer"
        whileHover={{ scale: 1.04 }}
        whileTap={{ scale: 0.97 }}
      >
        <div className="flex items-center justify-center w-8 h-8 bg-white bg-opacity-20 rounded-xl">
          <MusicNoteIcon className="w-5 h-5 text-white" />
        </div>
        <span className="text-white font-bold text-xl tracking-tight">StringSync</span>
      </motion.button>

      <div className="flex items-center gap-4">
        {showBack && (
          <motion.button
            onClick={onReset}
            initial={{ opacity: 0, x: 16 }}
            animate={{ opacity: 1, x: 0 }}
            className="text-white text-sm font-medium bg-white bg-opacity-20 
                       px-4 py-2 rounded-full hover:bg-opacity-30 transition-all"
            whileHover={{ scale: 1.04 }}
            whileTap={{ scale: 0.96 }}
          >
            ← New Analysis
          </motion.button>
        )}
      </div>
    </header>
  )
}
