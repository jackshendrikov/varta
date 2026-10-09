import { useEffect, useRef, useState } from 'react'
import * as Dialog from '@radix-ui/react-dialog'
import { ArrowUpRight, Menu, PanelLeftClose, PanelLeftOpen, X } from 'lucide-react'
import { Link, NavLink, Outlet, useLocation } from 'react-router'
import { Button } from '@/components/ui/button'
import { LogoutButton } from '@/features/auth/logout-button'
import { GlobalSearch } from '@/features/search/global-search'
import { cn } from '@/lib/utils'
import { navigation } from './navigation'

function Navigation({ collapsed = false, onNavigate }: { collapsed?: boolean; onNavigate?: () => void }) {
  return (
    <nav aria-label="Основна навігація" className="space-y-1.5">
      {navigation.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          onClick={onNavigate}
          title={collapsed ? label : undefined}
          aria-label={collapsed ? label : undefined}
          className={({ isActive }) =>
            cn('nav-link', isActive && 'nav-link-active', collapsed && 'justify-center px-0')
          }
        >
          <Icon aria-hidden="true" className="size-5 shrink-0" />
          <span className={collapsed ? 'sr-only' : ''}>{label}</span>
        </NavLink>
      ))}
      {import.meta.env.DEV && (
        <NavLink to="/dev/components" onClick={onNavigate} className="nav-link text-xs" title="Компоненти · демо">
          <span aria-hidden="true">◇</span>
          <span className={collapsed ? 'sr-only' : ''}>Компоненти · демо</span>
        </NavLink>
      )}
    </nav>
  )
}

function Brand({ collapsed = false, onNavigate }: { collapsed?: boolean; onNavigate?: () => void }) {
  return (
    <Link
      to="/dashboard"
      onClick={onNavigate}
      aria-label="Varta - головна"
      className={cn('flex h-12 items-center gap-3', collapsed && 'justify-center')}
    >
      <img src="/varta-mark.svg" width="40" height="40" alt="" className="block size-10 shrink-0" />
      {!collapsed && <span className="text-2xl leading-10 font-bold tracking-tight text-white">Varta</span>}
    </Link>
  )
}

export function AppShell() {
  const [collapsed, setCollapsed] = useState(() => {
    try {
      return localStorage.getItem('varta.sidebar.collapsed') === 'true'
    } catch {
      return false
    }
  })
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()
  const main = useRef<HTMLElement>(null)
  const previousPath = useRef(location.pathname)
  const mobileNavigated = useRef(false)
  const page = navigation.find(({ to }) => location.pathname.startsWith(to))

  useEffect(() => {
    if (previousPath.current !== location.pathname) {
      main.current?.focus()
      window.scrollTo(0, 0)
      previousPath.current = location.pathname
    }
  }, [location.pathname])

  function toggleSidebar() {
    const next = !collapsed
    setCollapsed(next)
    try {
      localStorage.setItem('varta.sidebar.collapsed', String(next))
    } catch {
      /* Сховище може бути заборонене браузером. */
    }
  }

  function closeAfterNavigation() {
    mobileNavigated.current = true
    setMobileOpen(false)
  }

  return (
    <div className={cn('app-shell', collapsed && 'app-shell-collapsed')}>
      <a
        className="skip-link"
        href="#main"
        onClick={(event) => {
          event.preventDefault()
          main.current?.focus()
        }}
      >
        Перейти до вмісту
      </a>
      <aside id="desktop-navigation" className="desktop-sidebar">
        <Brand collapsed={collapsed} />
        <div className="mt-10">
          <Navigation collapsed={collapsed} />
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <Button
            className="hidden md:inline-flex"
            variant="ghost"
            size="icon"
            onClick={toggleSidebar}
            aria-label={collapsed ? 'Розгорнути меню' : 'Згорнути меню'}
            aria-expanded={!collapsed}
            aria-controls="desktop-navigation"
          >
            {collapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
          </Button>
          <Dialog.Root open={mobileOpen} onOpenChange={setMobileOpen}>
            <Dialog.Trigger asChild>
              <Button variant="ghost" size="icon" className="md:hidden" aria-label="Відкрити меню">
                <Menu />
              </Button>
            </Dialog.Trigger>
            <Dialog.Portal>
              <Dialog.Overlay className="fixed inset-0 z-40 bg-black/45" />
              <Dialog.Content
                className={
                  'fixed inset-y-0 left-0 z-50 flex w-[min(304px,calc(100%-32px))] flex-col gap-8 ' +
                  'sidebar-scroll overflow-y-auto bg-sidebar p-5 text-sidebar-foreground'
                }
                onCloseAutoFocus={(event) => {
                  if (mobileNavigated.current) {
                    event.preventDefault()
                    main.current?.focus()
                    mobileNavigated.current = false
                  }
                }}
              >
                <Dialog.Title className="sr-only">Меню Varta</Dialog.Title>
                <Dialog.Description className="sr-only">Перейдіть до потрібного розділу.</Dialog.Description>
                <div className="flex items-center justify-between">
                  <Brand onNavigate={closeAfterNavigation} />
                  <Dialog.Close asChild>
                    <Button variant="ghost" size="icon" aria-label="Закрити меню">
                      <X />
                    </Button>
                  </Dialog.Close>
                </div>
                <Navigation onNavigate={closeAfterNavigation} />
              </Dialog.Content>
            </Dialog.Portal>
          </Dialog.Root>
          <span className="min-w-0 truncate text-sm text-muted-foreground">
            <span className="hidden sm:inline">
              Робочий простір{' '}
              <span className="mx-2 text-border" aria-hidden="true">
                /
              </span>
            </span>
            <span className="font-semibold text-foreground">{page?.label ?? 'Varta'}</span>
          </span>
          <div className="ml-auto flex items-center gap-2 sm:gap-4">
            <GlobalSearch />
            <LogoutButton />
          </div>
        </header>
        <main id="main" ref={main} tabIndex={-1} className="main-content">
          <Outlet />
        </main>
        <AppFooter />
      </div>
    </div>
  )
}

function AppFooter() {
  return (
    <footer className="app-footer">
      <p>
        <span className="font-semibold text-foreground">Varta</span> · аналітика публічних закупівель для громадського
        контролю
      </p>
      <p className="app-footer-meta">
        <span>
          Дані:{' '}
          <a href="https://prozorro.gov.ua/" target="_blank" rel="noreferrer">
            Prozorro
            <ArrowUpRight aria-hidden="true" className="size-3.5" />
            <span className="sr-only"> (відкриється в новій вкладці)</span>
          </a>
        </span>
        <span>© {new Date().getFullYear()}</span>
      </p>
    </footer>
  )
}
