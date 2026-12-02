import React, { useEffect, useState } from 'react'
import {
  Activity, BookOpen, CheckSquare, FileSpreadsheet, FlaskConical,
  GitCompare, LayoutDashboard, LogOut, Menu, Moon, Search, Sparkles, Sun, Workflow,
} from 'lucide-react'
import type { AnalysisResponse } from './types'
import { LoginPage } from './pages/LoginPage'
import { OverviewPage } from './pages/OverviewPage'
import { AnalyzePage } from './pages/AnalyzePage'
import { BatchPage } from './pages/BatchPage'
import { PipelineExplorerPage } from './pages/PipelineExplorerPage'
import { DuplicatesPage } from './pages/DuplicatesPage'
import { EmergingIssuesPage } from './pages/EmergingIssuesPage'
import { ModelLabPage } from './pages/ModelLabPage'
import { ReviewQueuePage } from './pages/ReviewQueuePage'
import { ResearchPage } from './pages/ResearchPage'
import { usePersistedState } from './utils/usePersistedState'

type PageId =
  | 'overview' | 'analyze' | 'batch' | 'pipeline'
  | 'duplicates' | 'emerging' | 'modellab' | 'review' | 'research'

const NAV_ITEMS: { id: PageId; label: string; icon: React.ReactNode; adminOnly?: boolean }[] = [
  { id: 'analyze', label: 'Analyse Complaint', icon: <Search className="w-4 h-4" /> },
  { id: 'batch', label: 'Batch Analysis', icon: <FileSpreadsheet className="w-4 h-4" /> },
  { id: 'pipeline', label: 'NLP Pipeline Explorer', icon: <Workflow className="w-4 h-4" /> },
  { id: 'duplicates', label: 'Duplicate Intelligence', icon: <GitCompare className="w-4 h-4" /> },
  { id: 'emerging', label: 'Emerging Issues', icon: <Sparkles className="w-4 h-4" /> },
  { id: 'review', label: 'Human Review Queue', icon: <CheckSquare className="w-4 h-4" /> },
  { id: 'overview', label: 'Overview Dashboard', icon: <LayoutDashboard className="w-4 h-4" />, adminOnly: true },
  { id: 'modellab', label: 'Model Laboratory', icon: <FlaskConical className="w-4 h-4" />, adminOnly: true },
  { id: 'research', label: 'Research & Methodology', icon: <BookOpen className="w-4 h-4" />, adminOnly: true },
]

export default function App() {
  const [session, setSession] = usePersistedState<{ username: string; role: 'user' | 'admin'; displayName: string } | null>(
    'civiclens_session',
    null
  )
  const [storedPage, setStoredPage] = usePersistedState<PageId>('civiclens_page', 'analyze')
  const page = NAV_ITEMS.some((item) => item.id === storedPage) ? storedPage : 'analyze'
  const setPage = (next: PageId) => setStoredPage(next)
  const [collapsed, setCollapsed] = usePersistedState<boolean>('civiclens_sidebar_collapsed', false)
  const [darkMode, setDarkMode] = usePersistedState<boolean>('civiclens_dark_mode', false)
  const [analytics, setAnalytics] = useState<any>(null)
  const [metrics, setMetrics] = useState<any>(null)
  const [models, setModels] = useState<any>(null)
  const [topics, setTopics] = useState<any>(null)
  const [health, setHealth] = useState<any>(null)
  const [lastResult, setLastResult] = usePersistedState<AnalysisResponse | null>('civiclens_last_result', null)

  useEffect(() => {
    if (!session) return
    const currentItem = NAV_ITEMS.find((item) => item.id === page)
    if (currentItem?.adminOnly && session.role !== 'admin') {
      setPage('analyze')
    }
  }, [session, page])

  const refreshAnalytics = () => {
    fetch('/api/analytics')
      .then((r) => r.json())
      .then(setAnalytics)
      .catch(() => null)
  }

  useEffect(() => {
    if (page === 'overview') {
      refreshAnalytics()
    }
  }, [page])

  useEffect(() => {
    Promise.all([
      fetch('/health').then((r) => r.json()).catch(() => null),
      fetch('/api/analytics').then((r) => r.json()).catch(() => null),
      fetch('/api/metrics').then((r) => r.json()).catch(() => null),
      fetch('/api/models').then((r) => r.json()).catch(() => null),
      fetch('/api/topics').then((r) => r.json()).catch(() => null),
    ]).then(([h, a, m, mod, t]) => {
      setHealth(h)
      setAnalytics(a)
      setMetrics(m)
      setModels(mod)
      setTopics(t)
    })
  }, [])

  if (!session) {
    return (
      <LoginPage
        darkMode={darkMode}
        onToggleDark={() => setDarkMode(!darkMode)}
        onLogin={(s) => {
          setSession(s)
          setPage('analyze')
        }}
      />
    )
  }

  return (
    <div className={darkMode ? 'dark bg-slate-900 text-slate-100 min-h-screen flex' : 'bg-slate-50 text-slate-900 min-h-screen flex'}>
      {/* Collapsible Sidebar */}
      <aside className={`${collapsed ? 'w-16' : 'w-64'} transition-all duration-200 border-r ${darkMode ? 'bg-slate-950 border-slate-800' : 'bg-white border-slate-200'} flex flex-col shrink-0`}>
        <div className="p-4 flex items-center justify-between border-b border-slate-200 dark:border-slate-800">
          {!collapsed && (
            <div>
              <div className="font-bold text-lg tracking-tight text-blue-600 dark:text-blue-400">CivicLens</div>
              <div className="text-[10px] opacity-60 uppercase tracking-wider">{session.displayName}</div>
            </div>
          )}
          <button onClick={() => setCollapsed(!collapsed)} className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800">
            <Menu className="w-4 h-4" />
          </button>
        </div>

        <nav className="flex-1 p-2 space-y-1 overflow-y-auto">
          {NAV_ITEMS.filter((item) => !item.adminOnly || session.role === 'admin').map((item, idx, arr) => {
            const showAdminHeader = item.adminOnly && (idx === 0 || !arr[idx - 1].adminOnly)
            return (
              <React.Fragment key={item.id}>
                {showAdminHeader && !collapsed && (
                  <div className="px-3 pt-3 pb-1 text-[10px] font-bold uppercase tracking-wider opacity-50">
                    Administrator Tools
                  </div>
                )}
                <button
                  onClick={() => setPage(item.id)}
                  className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-xs font-medium transition-colors ${
                    page === item.id
                      ? 'bg-blue-600 text-white'
                      : 'hover:bg-slate-100 dark:hover:bg-slate-800 opacity-85'
                  }`}
                  title={item.label}
                >
                  {item.icon}
                  {!collapsed && <span>{item.label}</span>}
                </button>
              </React.Fragment>
            )
          })}
        </nav>

        <div className="p-3 border-t border-slate-200 dark:border-slate-800 flex items-center justify-between text-xs">
          {!collapsed && (
            <div className="flex items-center gap-1.5 opacity-75">
              <Activity className={`w-3.5 h-3.5 ${health?.status === 'ok' ? 'text-emerald-500' : 'text-rose-500'}`} />
              <span>{health?.status === 'ok' ? 'API Online' : 'Connecting...'}</span>
            </div>
          )}
          <div className="flex items-center gap-1">
            <button onClick={() => setDarkMode(!darkMode)} className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800" title="Toggle theme">
              {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4" />}
            </button>
            <button
              onClick={() => {
                setSession(null)
                setPage('analyze')
                try {
                  localStorage.removeItem('civiclens_analyze_text_v2')
                  localStorage.removeItem('civiclens_analyze_location_v2')
                  localStorage.removeItem('civiclens_dup_text_v2')
                } catch {
                  // Ignore storage errors
                }
              }}
              className="p-1.5 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 text-rose-500"
              title="Sign out"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 p-6 md:p-8 overflow-y-auto">
        {page === 'overview' && <OverviewPage analytics={analytics} metrics={metrics} darkMode={darkMode} />}
        {page === 'analyze' && <AnalyzePage onAnalyzed={(r) => setLastResult(r)} lastResult={lastResult} darkMode={darkMode} />}
        {page === 'batch' && <BatchPage darkMode={darkMode} />}
        {page === 'pipeline' && <PipelineExplorerPage result={lastResult} darkMode={darkMode} />}
        {page === 'duplicates' && <DuplicatesPage darkMode={darkMode} />}
        {page === 'emerging' && <EmergingIssuesPage topics={topics} darkMode={darkMode} />}
        {page === 'modellab' && <ModelLabPage models={models} metrics={metrics} darkMode={darkMode} />}
        {page === 'review' && <ReviewQueuePage darkMode={darkMode} />}
        {page === 'research' && <ResearchPage metrics={metrics} darkMode={darkMode} />}
      </main>
    </div>
  )
}
