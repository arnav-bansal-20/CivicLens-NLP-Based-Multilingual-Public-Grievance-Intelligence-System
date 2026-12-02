import { useEffect, useState } from 'react'

/**
 * React state hook backed by localStorage so UI state survives page refreshes and tab switches.
 */
export function usePersistedState<T>(key: string, defaultValue: T) {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key)
      return raw !== null ? (JSON.parse(raw) as T) : defaultValue
    } catch {
      return defaultValue
    }
  })

  useEffect(() => {
    try {
      if (value === null || value === undefined) {
        localStorage.removeItem(key)
      } else {
        localStorage.setItem(key, JSON.stringify(value))
      }
    } catch {
      // Ignore storage quota or private-browsing errors
    }
  }, [key, value])

  return [value, setValue] as const
}
