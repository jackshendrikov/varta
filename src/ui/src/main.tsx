import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router'
import { QueryClientProvider } from '@tanstack/react-query'
import '@fontsource-variable/manrope'
import '@/styles/globals.css'
import { App } from '@/app/app'
import { createQueryClient } from '@/lib/query'

const root = document.getElementById('root')
if (!root) throw new Error('Відсутній кореневий елемент застосунку')

createRoot(root).render(
  <StrictMode>
    <QueryClientProvider client={createQueryClient()}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
)
