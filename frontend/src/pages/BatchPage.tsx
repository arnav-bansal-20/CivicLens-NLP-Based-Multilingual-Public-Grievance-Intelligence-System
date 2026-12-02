import React, { useState } from 'react'
import { Download, Trash2, Upload } from 'lucide-react'
import { usePersistedState } from '../utils/usePersistedState'

export const BatchPage: React.FC<{ darkMode: boolean }> = ({ darkMode }) => {
  const [rows, setRows] = usePersistedState<any[]>('civiclens_batch_rows', [])
  const [filterText, setFilterText] = usePersistedState<string>('civiclens_batch_filter', '')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res = await fetch('/api/batch-analyze', { method: 'POST', body: fd })
      if (!res.ok) throw new Error(await res.text())
      const data = await res.json()
      setRows(data.results || [])
    } catch (err: any) {
      setError(err.message || 'Batch upload failed')
    } finally {
      setLoading(false)
    }
  }

  const exportCsv = () => {
    if (!rows.length) return
    const headers = Object.keys(rows[0])
    const csv = [
      headers.join(','),
      ...rows.map((r) => headers.map((h) => JSON.stringify(r[h] ?? '')).join(',')),
    ].join('\n')
    const blob = new Blob([csv], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'civiclens_batch_results.csv'
    a.click()
  }

  const filtered = rows.filter(
    (r) =>
      r.text?.toLowerCase().includes(filterText.toLowerCase()) ||
      r.predicted_category?.toLowerCase().includes(filterText.toLowerCase()) ||
      r.predicted_urgency?.toLowerCase().includes(filterText.toLowerCase())
  )

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Batch Analysis</h2>
        <p className="text-sm opacity-75">Upload a CSV (with a <code>text</code> column and optional <code>location</code>/<code>timestamp</code>) for bulk triage and export.</p>
      </div>

      <div className={`p-5 rounded-xl border ${card} flex flex-wrap items-center justify-between gap-4`}>
        <label className="flex items-center gap-2 px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium cursor-pointer">
          <Upload className="w-4 h-4" />
          {loading ? 'Processing...' : 'Upload CSV (max 2MB)'}
          <input type="file" accept=".csv" className="hidden" onChange={handleUpload} />
        </label>
        <div className="flex items-center gap-3">
          <input
            type="text"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="Filter results..."
            className="px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-700 bg-transparent text-sm"
          />
          <button
            onClick={exportCsv}
            disabled={!rows.length}
            className="px-4 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-sm flex items-center gap-1.5 disabled:opacity-40"
          >
            <Download className="w-4 h-4" /> Export CSV
          </button>
          {rows.length > 0 && (
            <button
              onClick={() => setRows([])}
              className="px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-sm flex items-center gap-1.5 text-rose-500 hover:bg-rose-500/10"
              title="Clear displayed batch results"
            >
              <Trash2 className="w-4 h-4" /> Clear
            </button>
          )}
        </div>
      </div>

      {error && <div className="p-3 rounded-lg bg-rose-500/10 text-rose-500 text-sm">{error}</div>}

      {filtered.length > 0 && (
        <div className={`rounded-xl border overflow-x-auto ${card}`}>
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-900/50">
              <tr>
                <th className="p-3">ID</th>
                <th className="p-3">Complaint Text</th>
                <th className="p-3">Lang</th>
                <th className="p-3">Category</th>
                <th className="p-3">Urgency</th>
                <th className="p-3">Conf</th>
                <th className="p-3">Review</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((r) => (
                <tr key={r.complaint_id} className="border-b border-slate-200/60 dark:border-slate-700/60">
                  <td className="p-3 font-mono">{r.complaint_id}</td>
                  <td className="p-3 max-w-md">{r.text}</td>
                  <td className="p-3 uppercase">{r.detected_language}</td>
                  <td className="p-3 font-medium">{r.predicted_category}</td>
                  <td className="p-3">{r.predicted_urgency}</td>
                  <td className="p-3 font-mono">{(r.calibrated_confidence * 100).toFixed(1)}%</td>
                  <td className="p-3">{r.requires_human_review ? 'Required' : 'Auto'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
