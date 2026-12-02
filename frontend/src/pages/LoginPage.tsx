import React, { useState } from 'react'
import { Lock, ShieldCheck, User } from 'lucide-react'

interface Props {
  onLogin: (session: { username: string; role: 'user' | 'admin'; displayName: string }) => void
  darkMode: boolean
  onToggleDark: () => void
}

export const LoginPage: React.FC<Props> = ({ onLogin, darkMode, onToggleDark }) => {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    setLoading(true)
    try {
      const res = await fetch('/api/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      })
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail || 'Invalid credentials')
      }
      const data = await res.json()
      onLogin({ username: data.username, role: data.role, displayName: data.display_name })
    } catch (err: any) {
      setError(err.message || 'Login failed')
    } finally {
      setLoading(false)
    }
  }

  const card = darkMode ? 'bg-slate-800 border-slate-700 text-slate-100' : 'bg-white border-slate-200 text-slate-900'
  const inputCls = darkMode
    ? 'bg-slate-900 border-slate-700 text-slate-100'
    : 'bg-slate-50 border-slate-300 text-slate-900'

  return (
    <div className={darkMode ? 'dark bg-slate-950 text-slate-100 min-h-screen flex items-center justify-center p-4' : 'bg-slate-100 text-slate-900 min-h-screen flex items-center justify-center p-4'}>
      <div className={`w-full max-w-md p-7 rounded-2xl border shadow-sm space-y-6 ${card}`}>
        <div className="flex items-start justify-between">
          <div>
            <div className="text-2xl font-bold text-blue-600 dark:text-blue-400">CivicLens</div>
            <div className="text-xs opacity-70 mt-0.5">Explainable Multilingual Grievance Intelligence</div>
          </div>
          <button
            type="button"
            onClick={onToggleDark}
            className="text-xs px-2.5 py-1 rounded-lg border border-slate-300 dark:border-slate-600 opacity-80 hover:opacity-100"
          >
            {darkMode ? 'Light' : 'Dark'}
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-medium mb-1">Username</label>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="operator or admin"
              required
              className={`w-full px-3 py-2 rounded-lg border text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 ${inputCls}`}
            />
          </div>
          <div>
            <label className="block text-xs font-medium mb-1">Password</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              required
              className={`w-full px-3 py-2 rounded-lg border text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 ${inputCls}`}
            />
          </div>

          {error && <div className="p-2.5 rounded-lg bg-rose-500/10 text-rose-500 text-xs">{error}</div>}

          <button
            type="submit"
            disabled={loading}
            className="w-full py-2.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white font-medium text-sm flex items-center justify-center gap-2 disabled:opacity-50"
          >
            <Lock className="w-4 h-4" />
            {loading ? 'Signing in...' : 'Sign In'}
          </button>
        </form>

        <div className="pt-4 border-t border-slate-200 dark:border-slate-700 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider opacity-60">Quick Demo Credentials</div>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => {
                setUsername('operator')
                setPassword('civiclens123')
              }}
              className="p-2.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-700/50 text-left text-xs"
            >
              <div className="font-semibold flex items-center gap-1.5"><User className="w-3.5 h-3.5 text-blue-500" /> User (Ops)</div>
              <div className="opacity-70 font-mono text-[11px] mt-0.5">operator / civiclens123</div>
            </button>
            <button
              type="button"
              onClick={() => {
                setUsername('admin')
                setPassword('admin123')
              }}
              className="p-2.5 rounded-lg border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-700/50 text-left text-xs"
            >
              <div className="font-semibold flex items-center gap-1.5"><ShieldCheck className="w-3.5 h-3.5 text-emerald-500" /> Admin</div>
              <div className="opacity-70 font-mono text-[11px] mt-0.5">admin / admin123</div>
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
