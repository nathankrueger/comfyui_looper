import json
import logging
import os
import threading
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class EventLog:
    """
    What happened during a run, who did it and why: one JSON object per line in the run folder.
    People and programs both read it, so that either can pick up where the other left off.
    """

    FILENAME = 'events.jsonl'

    def __init__(self, output_folder: str):
        self._path = os.path.join(output_folder, self.FILENAME)
        self._lock = threading.Lock()
        self._events = self._load()

    def _load(self) -> list[dict[str, Any]]:
        """Read what earlier sessions of this run wrote."""
        events = []
        if os.path.exists(self._path):
            with open(self._path, 'r+', encoding='utf-8') as f:
                line = ''
                for line in f:
                    try:
                        events.append(json.loads(line))
                    except ValueError:
                        pass
                if line and not line.endswith('\n'):
                    f.write('\n')   # cut off by a crash: keep the next event off this line
        return events

    def add(self, event: str, **details: Any):
        """Record an event. Details that are None or empty are left out."""
        entry = {'time': datetime.now().astimezone().isoformat(timespec='seconds'), 'event': event}
        entry.update((k, v) for k, v in details.items() if v not in (None, '', {}))
        with self._lock:
            self._events.append(entry)
            try:
                with open(self._path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            except OSError as e:
                logger.warning("Could not write to %s: %s", self._path, e)

    def get(self, after: int = 0) -> list[dict[str, Any]]:
        """All events but the first `after`."""
        with self._lock:
            return self._events[max(0, after):]

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)
