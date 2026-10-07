import { Link } from 'react-router'
import { EmptyState } from '@/components/states'
import { Button } from '@/components/ui/button'

export function NotFoundPage() {
  return (
    <>
      <h1 className="mb-7">Сторінку не знайдено</h1>
      <EmptyState description="Перевірте адресу або поверніться до огляду.">
        <Button asChild>
          <Link to="/dashboard">До огляду</Link>
        </Button>
      </EmptyState>
    </>
  )
}
