import {
  BASE_TOKENS,
  applyPack,
  getPack,
  packModes,
  packs,
  registerPacks,
  resolveTokens,
  zenAliases,
} from '@nynxz/zenkit-ui/theme'

const modules = import.meta.glob('./themes/*.json', { eager: true }) as Record<string, any>
const rawPacks = Object.values(modules).map((m: any) => m.default ?? m)
registerPacks(rawPacks)

const PREFERRED_ORDER = [
  'midnight',
  'tokyo-night',
  'nynxz',
  'forest',
  'isotope',
  'dark',
  'light',
  'lotus',
  'gruvbox',
  'frappe',
  'latte',
  'aurora',
]

let lastKeys: string[] = []

export function themeOptions() {
  const all = packs().slice()
  all.sort((a, b) => {
    const ia = PREFERRED_ORDER.indexOf(a.id)
    const ib = PREFERRED_ORDER.indexOf(b.id)
    if (ia !== -1 || ib !== -1) return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib)
    return a.name.localeCompare(b.name)
  })
  return all.map((p) => ({ value: p.id, label: p.name }))
}

export function themeModes(id: string): string[] {
  const pack = getPack(id)
  return pack ? packModes(pack) : ['dark']
}

export function applyTheme(id: string, requestedMode: string = 'dark'): string {
  const root = document.documentElement
  const pack = getPack(id)
  const modes = pack ? packModes(pack) : ['dark']
  const mode = modes.includes(requestedMode as any) ? requestedMode : modes[0] || 'dark'

  for (const k of lastKeys) root.style.removeProperty(k)

  const resolved: Record<string, string> = {
    ...BASE_TOKENS,
    ...(pack ? (resolveTokens(pack as any, mode as any) as Record<string, string>) : {}),
  }
  const aliases = zenAliases(resolved)
  const all = { ...resolved, ...aliases }
  for (const [k, v] of Object.entries(all)) root.style.setProperty(k, v)
  lastKeys = Object.keys(all)

  root.style.setProperty('--zen-focus-ring', 'color-mix(in srgb, var(--zen-accent) 60%, transparent)')
  root.style.setProperty('--zen-control-h', '28px')
  root.style.setProperty('--zen-control-h-sm', '24px')
  root.style.setProperty('--zen-switch-radius', '999px')
  root.setAttribute('data-zen-pack', id)
  root.classList.toggle('dark', mode === 'dark')
  document.body.classList.toggle('dark-theme', mode === 'dark')

  try {
    localStorage.setItem('dreamlite.studio.theme', id)
    localStorage.setItem('dreamlite.studio.mode', mode)
  } catch {
    /* storage unavailable */
  }
  return mode
}

export function savedTheme(): { id: string; mode: string } {
  try {
    return {
      id: localStorage.getItem('dreamlite.studio.theme') || 'midnight',
      mode: localStorage.getItem('dreamlite.studio.mode') || 'dark',
    }
  } catch {
    return { id: 'midnight', mode: 'dark' }
  }
}

export { applyPack, getPack }
