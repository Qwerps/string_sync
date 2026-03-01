import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import UploadCard from '../components/UploadCard'
import InstrumentSelector from '../components/InstrumentSelector'
import AnalyzeButton from '../components/AnalyzeButton'
import AnalysisProgress from '../components/AnalysisProgress'
import { analyzePerformance } from '../api/analyzePerformance'

function AudioIcon() {
  return (
    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
        d="M9 19V6l12-3v13M9 19c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zm12-3c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zM9 10l12-3" />
    </svg>
  )
}

function ScoreIcon() {
  return (
    <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
        d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
    </svg>
  )
}

const STEPS = [
  { n: '01', title: 'Drop in your recording', desc: '.wav or .mp3, any length' },
  { n: '02', title: 'Add the sheet music', desc: 'MusicXML exported from your notation software' },
  { n: '03', title: 'Pick your instrument and analyze', desc: 'Results ready in under a minute' },
]

export default function UploadPage({ onResults }) {
  const [audioFile, setAudioFile] = useState(null)
  const [scoreFile, setScoreFile] = useState(null)
  const [instrument, setInstrument] = useState('violin')
  const [target, setTarget] = useState(90)
  const [loading, setLoading] = useState(false)
  const [done, setDone] = useState(false)
  const [error, setError] = useState('')

  const canAnalyze = Boolean(audioFile && scoreFile && !loading)

  const handleAnalyze = async () => {
    if (!canAnalyze) return
    setError('')
    setDone(false)
    setLoading(true)
    try {
      const results = await analyzePerformance({ audioFile, scoreFile, instrument })
      // Snap progress bar to 100 % briefly before navigating
      setDone(true)
      setTimeout(() => {
        setLoading(false)
        setDone(false)
        onResults({ ...results, userTarget: target })
      }, 700)
    } catch (err) {
      setLoading(false)
      setDone(false)
      setError(err.message || 'Something went wrong. Please try again.')
    }
  }

  return (
    <main className="px-4 pb-12 md:px-10">
      <div className="relative z-10 grid grid-cols-1 lg:grid-cols-5 gap-6 max-w-6xl mx-auto">

        {/* Left — Intro */}
        <motion.div
          initial={{ opacity: 0, x: -24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5 }}
          className="lg:col-span-3 glass-card rounded-3xl p-7 shadow-card flex flex-col justify-between"
        >
          <div className="mb-8">
            <h2 className="text-2xl font-bold text-gray-800 mb-3 leading-snug">
              Instant feedback on your playing.
            </h2>
            <p className="text-gray-500 text-sm leading-relaxed max-w-md">
              Upload a recording alongside its score and StringSync breaks down your pitch and
              timing note by note — so you know exactly where to focus next session.
            </p>
          </div>

          <div>
            <p className="text-xs font-semibold text-gray-400 uppercase tracking-widest mb-4">How it works</p>
            <ul className="space-y-4">
              {STEPS.map((s, i) => (
                <motion.li
                  key={i}
                  initial={{ opacity: 0, x: -12 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.2 + i * 0.1 }}
                  className="flex items-start gap-4"
                >
                  <span className="flex-shrink-0 text-xs font-mono font-bold text-violet-400 mt-0.5 w-6">
                    {s.n}
                  </span>
                  <div>
                    <p className="text-sm font-semibold text-gray-700">{s.title}</p>
                    <p className="text-xs text-gray-400 mt-0.5">{s.desc}</p>
                  </div>
                </motion.li>
              ))}
            </ul>
          </div>
        </motion.div>

        {/* Right — Upload Card */}
        <motion.div
          initial={{ opacity: 0, x: 24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.1 }}
          className="lg:col-span-2 glass-card rounded-3xl p-7 shadow-card flex flex-col gap-6"
        >
          <AnimatePresence mode="wait">
            {loading ? (
              /* ── Analysis in progress ── */
              <motion.div
                key="progress"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -12 }}
                transition={{ duration: 0.3 }}
                className="flex flex-col gap-2"
              >
                <div className="flex items-center gap-3 mb-1">
                  <div className="w-10 h-10 rounded-2xl bg-gradient-to-br from-violet-500 to-cyan-400
                                  flex items-center justify-center">
                    <svg className="w-5 h-5 text-white animate-spin" fill="none" viewBox="0 0 24 24">
                      <circle className="opacity-25" cx="12" cy="12" r="10"
                              stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor"
                            d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                    </svg>
                  </div>
                  <div>
                    <h2 className="text-lg font-extrabold text-gray-800 leading-tight">Analyzing…</h2>
                    <p className="text-xs text-gray-400">Please keep this tab open</p>
                  </div>
                </div>
                <AnalysisProgress done={done} />
              </motion.div>
            ) : (
              /* ── Upload form ── */
              <motion.div
                key="form"
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -12 }}
                transition={{ duration: 0.3 }}
                className="flex flex-col gap-6"
              >
                <div className="flex items-center gap-3 mb-1">
                  <div className="w-10 h-10 rounded-2xl bg-gradient-to-br from-violet-500 to-cyan-400
                                  flex items-center justify-center">
                    <svg className="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                        d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
                    </svg>
                  </div>
                  <div>
                    <h2 className="text-lg font-bold text-gray-800 leading-tight">Upload files</h2>
                    <p className="text-xs text-gray-400">wav / mp3 · MusicXML</p>
                  </div>
                </div>

                <UploadCard
                  id="audio-upload"
                  accept=".wav,.mp3"
                  label="Performance Audio"
                  icon={<AudioIcon />}
                  file={audioFile}
                  onFile={setAudioFile}
                />

                <UploadCard
                  id="score-upload"
                  accept=".musicxml,.xml"
                  label="Reference Score (MusicXML)"
                  icon={<ScoreIcon />}
                  file={scoreFile}
                  onFile={setScoreFile}
                />

                <InstrumentSelector value={instrument} onChange={setInstrument} />

                {/* Target Score */}
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <label className="text-xs font-semibold text-gray-600">Target Score</label>
                    <span className="text-sm font-extrabold text-violet-600">{target}%</span>
                  </div>
                  <input
                    type="range"
                    min={50}
                    max={100}
                    step={1}
                    value={target}
                    onChange={(e) => setTarget(Number(e.target.value))}
                    className="w-full h-2 rounded-full appearance-none cursor-pointer"
                    style={{
                      background: `linear-gradient(to right, #7c3aed ${(target - 50) / 50 * 100}%, #e5e7eb ${(target - 50) / 50 * 100}%)`
                    }}
                  />
                  <div className="flex justify-between text-xs text-gray-400 mt-1">
                    <span>50%</span>
                    <span>100%</span>
                  </div>
                </div>

                <AnimatePresence>
                  {error && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={{ opacity: 0, height: 0 }}
                      className="bg-red-50 border border-red-200 rounded-2xl px-4 py-3
                                 text-xs text-red-600 font-medium"
                    >
                      ⚠ {error}
                    </motion.div>
                  )}
                </AnimatePresence>

                <AnalyzeButton
                  disabled={!canAnalyze}
                  loading={false}
                  onClick={handleAnalyze}
                />

                {!audioFile && !scoreFile && (
                  <p className="text-center text-xs text-gray-400">
                    Add both files to get started
                  </p>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      </div>
    </main>
  )
}
