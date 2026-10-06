import { useEffect, useRef, useState } from 'react'
import * as Dialog from '@radix-ui/react-dialog'
import {
  ArrowUpRight,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  X,
} from 'lucide-react'
import { Link, NavLink, Outlet, useLocation } from 'react-router'
import { Button } from '@/components/ui/button'
import { LogoutButton } from '@/features/auth/logout-button'
import { GlobalSearch } from '@/features/search/global-search'
import { cn } from '@/lib/utils'
import { navigation } from './navigation'

function Navigation({
  collapsed = false,
  onNavigate,
}: {
  collapsed?: boolean
  onNavigate?: () => void
}) {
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
            cn(
              'nav-link',
              isActive && 'nav-link-active',
              collapsed && 'justify-center px-0',
            )
          }
        >
          <Icon aria-hidden="true" className="size-5 shrink-0" />
          <span className={collapsed ? 'sr-only' : ''}>{label}</span>
        </NavLink>
      ))}
      {import.meta.env.DEV && (
        <NavLink
          to="/dev/components"
          onClick={onNavigate}
          className="nav-link text-xs"
          title="Компоненти · демо"
        >
          <span aria-hidden="true">◇</span>
          <span className={collapsed ? 'sr-only' : ''}>Компоненти · демо</span>
        </NavLink>
      )}
    </nav>
  )
}

function Brand({
  collapsed = false,
  onNavigate,
}: {
  collapsed?: boolean
  onNavigate?: () => void
}) {
  return (
    <Link
      to="/dashboard"
      onClick={onNavigate}
      aria-label="Varta — головна"
      className={cn(
        'flex min-h-12 items-center gap-3',
        collapsed && 'justify-center',
      )}
    >
      <img src="/varta-mark.svg" width="40" height="40" alt="" />
      {!collapsed && (
        <span>
          <span className="block text-2xl font-bold tracking-tight text-white">
            Varta
          </span>
          <span className="text-[10px] tracking-wide text-sidebar-foreground">
            Уважність до закупівель
          </span>
        </span>
      )}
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
        <Link
          to="/methodology"
          className={cn(
            'mt-auto rounded-xl border border-white/15 p-3 text-xs leading-6 text-sidebar-foreground',
            collapsed && 'p-2 text-center',
          )}
          aria-label="Джерела та пояснення даних"
        >
          {collapsed ? (
            <BookMark />
          ) : (
            <>
              <span className="block font-semibold text-white">
                Зрозуміти дані{' '}
                <ArrowUpRight
                  className="ml-1 inline size-3"
                  aria-hidden="true"
                />
              </span>
              Джерела, пріоритет і межі аналізу
            </>
          )}
        </Link>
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
              <Button
                variant="ghost"
                size="icon"
                className="md:hidden"
                aria-label="Відкрити меню"
              >
                <Menu />
              </Button>
            </Dialog.Trigger>
            <Dialog.Portal>
              <Dialog.Overlay className="fixed inset-0 z-40 bg-black/45" />
              <Dialog.Content
                className="fixed inset-y-0 left-0 z-50 flex w-[min(304px,calc(100%-32px))] flex-col gap-8 overflow-y-auto bg-sidebar p-5 text-sidebar-foreground"
                onCloseAutoFocus={(event) => {
                  if (mobileNavigated.current) {
                    event.preventDefault()
                    main.current?.focus()
                    mobileNavigated.current = false
                  }
                }}
              >
                <Dialog.Title className="sr-only">Меню Varta</Dialog.Title>
                <Dialog.Description className="sr-only">
                  Перейдіть до потрібного розділу.
                </Dialog.Description>
                <div className="flex items-center justify-between">
                  <Brand onNavigate={closeAfterNavigation} />
                  <Dialog.Close asChild>
                    <Button
                      variant="ghost"
                      size="icon"
                      aria-label="Закрити меню"
                    >
                      <X />
                    </Button>
                  </Dialog.Close>
                </div>
                <Navigation onNavigate={closeAfterNavigation} />
              </Dialog.Content>
            </Dialog.Portal>
          </Dialog.Root>
          <span className="text-sm text-muted-foreground">
            Робочий простір{' '}
            <span className="mx-2 text-border" aria-hidden="true">
              /
            </span>
            <span className="font-semibold text-foreground">
              {page?.label ?? 'Varta'}
            </span>
          </span>
          <div className="ml-auto flex items-center gap-2 sm:gap-4">
            <GlobalSearch />
            <Link
              to="/methodology"
              className="hidden min-h-11 items-center text-xs font-semibold text-primary lg:flex"
            >
              Про дані{' '}
              <ArrowUpRight aria-hidden="true" className="ml-1 size-3.5" />
            </Link>
            <LogoutButton />
          </div>
        </header>
        <main id="main" ref={main} tabIndex={-1} className="main-content">
          <Outlet />
        </main>
        <footer className="px-4 pb-6 text-xs leading-6 text-muted-foreground sm:px-8">
          Varta · Сигнал допомагає обрати напрям перевірки. Висновок потребує
          доказів.
        </footer>
      </div>
    </div>
  )
}

function BookMark() {
  return <ArrowUpRight aria-hidden="true" className="mx-auto size-5" />
}
