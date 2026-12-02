import React, { useEffect, useState } from 'react'
import { Download, RefreshCw } from 'lucide-react'

const CATEGORIES = [
  'Water Supply', 'Electricity', 'Roads & Infrastructure', 'Sanitation & Waste',
  'Drainage & Sewage', 'Public Health', 'Transportation & Traffic',
  'Environment & Trees', 'Public Safety', 'Other',
]
const URGENCIES = ['Low', 'Medium', 'High', 'Critical']

export const ReviewQueuePage: React.FC<{ darkMode: boolean }> = ({ darkMode }) => {
  const [items, setItems] = useState<any[]>([])
  const [edits, setEdits] = useState<Record<string, { cat: string; urg: string }>>({})
  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'

  const loadQueue = async () => {
    const res = await fetch('/api/review-queue?only_pending=false')
    const data = await res.json()
    setItems(data.items || [])
  }

  useEffect(() => {
    loadQueue()
  }, [])

  const saveReview = async (item: any) => {
    const ed = edits[item.complaint_id] || { cat: item.predicted_category, urg: item.predicted_urgency }
    await fetch('/api/feedback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        complaint_id: item.complaint_id,
        reviewed_category: ed.cat,
        reviewed_urgency: ed.urg,
        review_status: 'reviewed',
      }),
    })
    loadQueue()
  }

  const exportJsonl = () => {
    const lines = items.map((i) => JSON.stringify(i)).join('\n')
    const blob = new Blob([lines], { type: 'application/jsonl' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = 'civiclens_human_annotations.jsonl'
    a.click()
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap justify-between items-center gap-3">
        <div>
          <h2 className="text-2xl font-bold">Human Review Queue</h2>
          <p className="text-sm opacity-75">Inspect low-confidence or critical complaints and record validated annotations (never auto-retrains unvalidated).</p>
        </div>
        <div className="flex gap-2">
          <button onClick={loadQueue} className="px-3 py-1.5 rounded-lg border border-slate-300 dark:border-slate-600 text-xs flex items-center gap-1.5">
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
          <button onClick={exportJsonl} disabled={!items.length} className="px-3 py-1.5 rounded-lg bg-blue-600 text-white text-xs flex items-center gap-1.5 disabled:opacity-40">
            <Download className="w-3.5 h-3.5" /> Export Annotations
          </button>
        </div>
      </div>

      <div className="space-y-3">
        {items.map((item) => {
          const cur = edits[item.complaint_id] || {
            cat: item.reviewed_category || item.predicted_category,
            urg: item.reviewed_urgency || item.predicted_urgency,
          }
          return (
            <div key={item.complaint_id} className={`p-4 rounded-xl border ${card} space-y-2 text-xs`}>
              <div className="flex justify-between items-center">
                <span className="font-mono font-semibold">{item.complaint_id} • Conf: {(item.calibrated_confidence * 100).toFixed(1)}%</span>
                <span className={`px-2 py-0.5 rounded-full font-semibold ${item.review_status === 'reviewed' ? 'bg-emerald-500/20 text-emerald-500' : 'bg-amber-500/20 text-amber-500'}`}>
                  {item.review_status}
                </span>
              </div>
              <div className="text-sm">{item.text}</div>
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <select
                  value={cur.cat}
                  onChange={(e) => setEdits((p) => ({ ...p, [item.complaint_id]: { ...cur, cat: e.target.value } }))}
                  className="px-2.5 py-1 rounded border border-slate-300 dark:border-slate-700 bg-transparent"
                >
                  {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
                <select
                  value={cur.urg}
                  onChange={(e) => setEdits((p) => ({ ...p, [item.complaint_id]: { ...cur, urg: e.target.value } }))}
                  className="px-2.5 py-1 rounded border border-slate-300 dark:border-slate-700 bg-transparent"
                >
                  {URGENCIES.map((u) => <option key={u} value={u}>{u}</option>)}
                </select>
                <button onClick={() => saveReview(item)} className="px-3 py-1 rounded bg-emerald-600 text-white font-medium">
                  Save Validated Label
                </button>
              </div>
            </div>
          )
        })}
        {!items.length && (
          <div className={`p-8 rounded-xl border ${card} text-center text-sm opacity-70`}>
            No analyzed complaints in queue yet. Analyse a complaint first!
          </div>
        )}
      </div>
    </div>
  )
}
