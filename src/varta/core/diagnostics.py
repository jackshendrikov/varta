import threading

import psutil


class MemorySampler:
    """Відстежує пікове споживання пам'яті (RSS у байтах) процесу у фоновому потоці."""

    def __init__(self, thread_name: str, interval_s: float = 0.1) -> None:
        self._interval_s = interval_s
        self._process = psutil.Process()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=thread_name, daemon=True)
        self.peak = 0

    def _run(self) -> None:
        """Періодично опитує RSS процесу та оновлює пікове значення до сигналу зупинки."""
        while not self._stop.is_set():
            self.peak = max(self.peak, self._process.memory_info().rss)
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        """Ініціалізує початковий RSS та запускає фоновий потік вимірювання."""
        self.peak = self._process.memory_info().rss
        self._thread.start()

    def stop(self) -> None:
        """Сигналізує про зупинку фонового потоку та очікує на його завершення."""
        self._stop.set()
        self._thread.join(timeout=1.0)
