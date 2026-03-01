import ResultsDashboard from '../components/ResultsDashboard'

export default function ResultsPage({ results, onBack }) {
  if (!results) return null

  return (
    <main className="px-0 pb-12">
      <div className="px-4 md:px-10 pb-5">
        <h1 className="text-2xl font-extrabold text-white leading-tight">Performance Analysis</h1>
        <p className="text-white/60 text-sm mt-0.5">StringSync</p>
      </div>

      <ResultsDashboard results={results} />
    </main>
  )
}
