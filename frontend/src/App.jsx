import { useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import Header from './components/Header'
import UploadPage from './pages/UploadPage'
import ResultsPage from './pages/ResultsPage'

export default function App() {
  const [page, setPage] = useState('upload')
  const [results, setResults] = useState(null)

  const handleResults = (data) => {
    setResults(data)
    setPage('results')
  }

  const handleReset = () => {
    setResults(null)
    setPage('upload')
  }

  return (
    <div className="min-h-screen bg-gradient-brand font-sans">
      <Header onReset={handleReset} showBack={page === 'results'} />
      <AnimatePresence mode="wait">
        {page === 'upload' ? (
          <motion.div
            key="upload"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.4 }}
          >
            <UploadPage onResults={handleResults} />
          </motion.div>
        ) : (
          <motion.div
            key="results"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -20 }}
            transition={{ duration: 0.4 }}
          >
            <ResultsPage results={results} onBack={handleReset} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
