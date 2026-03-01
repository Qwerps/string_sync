import { useState, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'

export default function UploadCard({ accept, label, icon, onFile, file, id }) {
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const inputRef = useRef(null)

  const acceptedList = accept.split(',').map((s) => s.trim())

  const validate = (f) => {
    if (!f) return false
    const ext = '.' + f.name.split('.').pop().toLowerCase()
    if (!acceptedList.includes(ext)) {
      setError(`Invalid file type. Expected: ${accept}`)
      return false
    }
    setError('')
    return true
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    const f = e.dataTransfer.files[0]
    if (validate(f)) onFile(f)
  }

  const handleChange = (e) => {
    const f = e.target.files[0]
    if (validate(f)) onFile(f)
  }

  const handleRemove = (e) => {
    e.stopPropagation()
    onFile(null)
    setError('')
    if (inputRef.current) inputRef.current.value = ''
  }

  return (
    <div className="flex flex-col gap-2">
      <label className="text-sm font-medium text-gray-500">
        {label}
      </label>
      <motion.div
        onClick={() => !file && inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        animate={{
          borderColor: dragging ? '#7c3aed' : file ? '#06b6d4' : '#d1d5db',
          backgroundColor: dragging ? 'rgba(124,58,237,0.06)' : 'rgba(255,255,255,0.7)',
        }}
        transition={{ duration: 0.2 }}
        className={`relative rounded-2xl border-2 border-dashed p-5 flex items-center gap-4
          transition-shadow cursor-pointer group
          ${!file ? 'hover:border-violet-400 hover:bg-violet-50' : 'cursor-default'}`}
        style={{ minHeight: '80px' }}
      >
        <input
          ref={inputRef}
          type="file"
          accept={accept}
          id={id}
          onChange={handleChange}
          className="hidden"
        />

        <div className={`flex-shrink-0 w-10 h-10 rounded-xl flex items-center justify-center
          ${file ? 'bg-cyan-100 text-cyan-600' : 'bg-violet-100 text-violet-500'}`}>
          {icon}
        </div>

        <AnimatePresence mode="wait">
          {file ? (
            <motion.div
              key="file"
              initial={{ opacity: 0, x: 10 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -10 }}
              className="flex-1 min-w-0"
            >
              <p className="text-sm font-semibold text-gray-800 truncate">{file.name}</p>
              <p className="text-xs text-gray-400 mt-0.5">
                {(file.size / 1024).toFixed(1)} KB
              </p>
            </motion.div>
          ) : (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex-1"
            >
              <p className="text-sm font-medium text-gray-500">
                Drop file here or <span className="text-violet-600 font-semibold">browse</span>
              </p>
              <p className="text-xs text-gray-400 mt-0.5">{accept}</p>
            </motion.div>
          )}
        </AnimatePresence>

        {file && (
          <motion.button
            initial={{ opacity: 0, scale: 0.7 }}
            animate={{ opacity: 1, scale: 1 }}
            onClick={handleRemove}
            className="flex-shrink-0 w-7 h-7 rounded-full bg-gray-100 hover:bg-red-100 
                       hover:text-red-500 text-gray-400 flex items-center justify-center 
                       transition-colors text-lg leading-none font-bold"
          >
            ×
          </motion.button>
        )}
      </motion.div>

      <AnimatePresence>
        {error && (
          <motion.p
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            className="text-xs text-red-500 font-medium pl-1"
          >
            {error}
          </motion.p>
        )}
      </AnimatePresence>
    </div>
  )
}
