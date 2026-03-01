export async function analyzePerformance({ audioFile, scoreFile, instrument }) {
  const formData = new FormData()
  formData.append('audio', audioFile)
  formData.append('score', scoreFile)
  formData.append('instrument', instrument)

  let response
  try {
    response = await fetch('/api/analyze-performance', {
      method: 'POST',
      body: formData,
      signal: AbortSignal.timeout(600_000),
    })
  } catch (err) {
    if (err.name === 'TimeoutError' || err.name === 'AbortError') {
      throw new Error('Request timed out — analysis took longer than 10 minutes. Try a shorter recording.')
    }
    throw new Error('Could not reach the backend server. Make sure it is running on port 8000.')
  }

  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: response.statusText }))
    throw new Error(err.detail || `Server error (${response.status})`)
  }

  return await response.json()
}
