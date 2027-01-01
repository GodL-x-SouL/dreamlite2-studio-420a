export async function api<T = any>(path: string, options: RequestInit = {}): Promise<T> {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  })
  const text = await res.text()
  let data: any = null
  try {
    data = text ? JSON.parse(text) : null
  } catch {
    data = text
  }
  if (!res.ok) {
    const detail = data && typeof data === 'object' ? data.detail || data.message : data
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail || res.statusText))
  }
  return data as T
}

export function post<T = any>(path: string, body: any = {}): Promise<T> {
  return api<T>(path, { method: 'POST', body: JSON.stringify(body) })
}

export function mediaUrl(path: string): string {
  return `/api/media?path=${encodeURIComponent(path)}`
}

export function imageItems(list: any[]) {
  return (list || []).map((item: any) => {
    const p = Array.isArray(item) ? item[0] : item.path
    const label = Array.isArray(item) ? item[1] : item.label || item.name || p
    return { path: p, url: mediaUrl(p), label: label || p }
  })
}
