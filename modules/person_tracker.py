"""
Modulo de tracking de pessoas (trabalhadores).
Rastreia trabalhadores entre frames usando distancia de centros.
Para tracking mais robusto, considere integrar DeepSORT ou ByteTrack.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import config
from modules.detector import PersonDetection


@dataclass
class TrackedWorker:
    """Trabalhador rastreado ao longo do tempo."""
    worker_id: str
    current_center: Tuple[int, int]
    current_bbox: Tuple[int, int, int, int]
    first_seen: float
    last_seen: float
    tiles_attributed: int = 0
    total_rows_participated: set = field(default_factory=set)
    position_history: list = field(default_factory=list)  # [(timestamp, center), ...]
    is_active: bool = True

    @property
    def active_time_seconds(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def tiles_per_hour(self) -> float:
        t = self.active_time_seconds
        if t < 30:
            return 0.0
        return (self.tiles_attributed / t) * 3600


class PersonTracker:
    """
    Rastreia pessoas entre frames usando correspondencia por distancia.
    Implementacao simples baseada em centroide.
    """

    def __init__(self):
        self.workers: Dict[str, TrackedWorker] = {}
        self._next_worker_id = 0
        self._max_tracking_distance = 150  # pixels entre frames
        self._timeout_seconds = 10.0  # Tempo sem ver antes de desativar

    def reset(self):
        self.workers.clear()
        self._next_worker_id = 0

    def update(self, detections: List[PersonDetection],
               elapsed_seconds: float) -> List[TrackedWorker]:
        """
        Atualiza tracking com novas deteccoes de pessoas.
        Retorna lista de trabalhadores ativos.
        """
        # Desativar trabalhadores nao vistos recentemente
        for worker in self.workers.values():
            if worker.is_active and elapsed_seconds - worker.last_seen > self._timeout_seconds:
                worker.is_active = False

        if not detections:
            return self.get_active_workers()

        # Correspondencia entre deteccoes e trabalhadores ativos
        active = [w for w in self.workers.values() if w.is_active]
        unmatched_detections = list(range(len(detections)))
        matched_workers = set()

        if active:
            # Calcular matriz de distancias
            for w_idx, worker in enumerate(active):
                best_dist = self._max_tracking_distance
                best_det_idx = None

                for d_idx in unmatched_detections:
                    det = detections[d_idx]
                    dist = np.sqrt(
                        (worker.current_center[0] - det.center[0])**2 +
                        (worker.current_center[1] - det.center[1])**2
                    )
                    if dist < best_dist:
                        best_dist = dist
                        best_det_idx = d_idx

                if best_det_idx is not None:
                    # Atualizar trabalhador existente
                    det = detections[best_det_idx]
                    worker.current_center = det.center
                    worker.current_bbox = det.bbox
                    worker.last_seen = elapsed_seconds
                    worker.position_history.append((elapsed_seconds, det.center))
                    # Limitar historico
                    if len(worker.position_history) > 500:
                        worker.position_history = worker.position_history[-300:]

                    matched_workers.add(worker.worker_id)
                    unmatched_detections.remove(best_det_idx)

        # Criar novos trabalhadores para deteccoes nao correspondidas
        for d_idx in unmatched_detections:
            det = detections[d_idx]
            worker_id = "W%03d" % self._next_worker_id
            self._next_worker_id += 1

            self.workers[worker_id] = TrackedWorker(
                worker_id=worker_id,
                current_center=det.center,
                current_bbox=det.bbox,
                first_seen=elapsed_seconds,
                last_seen=elapsed_seconds,
                position_history=[(elapsed_seconds, det.center)]
            )

        return self.get_active_workers()

    def get_active_workers(self) -> List[TrackedWorker]:
        """Retorna trabalhadores ativos."""
        return [w for w in self.workers.values() if w.is_active]

    def get_worker(self, worker_id: str) -> Optional[TrackedWorker]:
        return self.workers.get(worker_id)

    def get_workers_summary(self) -> List[dict]:
        """Resumo de todos os trabalhadores para o frontend."""
        summary = []
        for wid in sorted(self.workers.keys()):
            w = self.workers[wid]
            summary.append({
                'worker_id': w.worker_id,
                'is_active': w.is_active,
                'tiles_attributed': w.tiles_attributed,
                'tiles_per_hour': round(w.tiles_per_hour, 1),
                'rows_participated': len(w.total_rows_participated),
                'active_time_seconds': round(w.active_time_seconds, 1)
            })
        return summary
