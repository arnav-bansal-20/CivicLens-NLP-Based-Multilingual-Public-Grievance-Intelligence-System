import React from 'react'

export const ResearchPage: React.FC<{ metrics: any; darkMode: boolean }> = ({ metrics, darkMode }) => {
  const card = darkMode ? 'bg-slate-800 border-slate-700' : 'bg-white border-slate-200'
  const datasets = metrics?.datasets || []

  return (
    <div className="space-y-6 max-w-5xl">
      <div>
        <h2 className="text-2xl font-bold">Research & Methodology</h2>
        <p className="text-sm opacity-75">CivicLens: Explainable Multilingual Public Grievance Intelligence with Context-Aware Prioritization and Cross-Lingual Duplicate Detection</p>
      </div>

      <div className={`p-5 rounded-xl border ${card} space-y-3 text-sm leading-relaxed`}>
        <h3 className="font-bold text-base">1. Problem Statement & Societal Impact</h3>
        <p>
          Municipal authorities receive high volumes of citizen grievances across English, Hindi (Devanagari), and Hinglish (code-mixed Romanized Hindi). Manual triage suffers from misrouting, delayed escalation of life-safety hazards, duplicate ticket inflation, and zero decision explainability. CivicLens provides human-in-the-loop NLP decision support without replacing human oversight.
        </p>

        <h3 className="font-bold text-base pt-2">2. Four Primary Research Contributions</h3>
        <ul className="list-disc pl-5 space-y-1">
          <li><b>Context-Aware Multilingual Duplicate Detection:</b> Combines multilingual semantic similarity, lexical/character n-grams, category compatibility, explicit location mismatch penalties, and temporal proximity with FAISS ANN retrieval.</li>
          <li><b>Context-Sensitive Grievance Prioritization:</b> Pairs text features with negation-scoped hazard detection (e.g., discounting <i>"no fire anymore"</i>), vulnerable population cues, and log-scaled incident durations.</li>
          <li><b>Uncertainty-Aware Decision Support:</b> Applies post-hoc Temperature Scaling (Guo et al., 2017) + Shannon entropy + OOD thresholding + Critical safety override to route uncertain cases to human review.</li>
          <li><b>Code-Mixed Text Robustness:</b> Combines Romanized Hindi transliteration glosses, character n-gram TF-IDF, and Subword FastText-style embeddings.</li>
        </ul>
      </div>

      <div className={`p-5 rounded-xl border ${card} space-y-3 text-xs`}>
        <h3 className="font-bold text-base">3. Verified Public Datasets</h3>
        <div className="space-y-2">
          {datasets.map((d: any) => (
            <div key={d.name} className="p-3 rounded-lg bg-slate-100 dark:bg-slate-900 space-y-1">
              <div className="font-semibold text-sm">{d.name} ({d.num_samples?.toLocaleString()} samples)</div>
              <div className="opacity-75">License: {d.license} | Source: {d.source_url}</div>
              <div><b>Intended Use:</b> {d.intended_use}</div>
              <div className="text-amber-600 dark:text-amber-400"><b>Known Limitations:</b> {d.limitations}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
