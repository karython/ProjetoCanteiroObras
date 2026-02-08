"""
Modulo de atribuicao.
Vincula eventos de colocacao de azulejo ao trabalhador mais proximo.
"""

import numpy as np
from typing import List, Optional, Tuple
import config
from modules.tile_tracker import ConfirmedTile
from modules.person_tracker import TrackedWorker, PersonTracker


class AttributionEngine:
    """
    Atribui azulejos recem-colocados ao trabalhador mais proximo.
    """

    def __init__(self, person_tracker: PersonTracker):
        self.person_tracker = person_tracker
        self.attribution_log: list = []  # [(timestamp, tile_id, worker_id, distance)]

    def reset(self):
        self.attribution_log.clear()

    def attribute_tiles(self, newly_confirmed: List[ConfirmedTile],
                        elapsed_seconds: float) -> List[Tuple[ConfirmedTile, Optional[str]]]:
        """
        Para cada azulejo recem-confirmado, encontra o trabalhador mais proximo
        e faz a atribuicao.

        Retorna lista de (tile, worker_id ou None).
        """
        active_workers = self.person_tracker.get_active_workers()
        results = []

        for tile in newly_confirmed:
            if not tile.is_newly_placed:
                # Azulejo pre-existente nao e atribuido
                results.append((tile, None))
                continue

            best_worker = None
            best_distance = config.MAX_ATTRIBUTION_DISTANCE_PIXELS

            for worker in active_workers:
                dist = np.sqrt(
                    (tile.center[0] - worker.current_center[0])**2 +
                    (tile.center[1] - worker.current_center[1])**2
                )
                if dist < best_distance:
                    best_distance = dist
                    best_worker = worker

            if best_worker is not None:
                tile.worker_id = best_worker.worker_id
                best_worker.tiles_attributed += 1
                if tile.row_id is not None:
                    best_worker.total_rows_participated.add(tile.row_id)

                self.attribution_log.append((
                    elapsed_seconds,
                    tile.tile_id,
                    best_worker.worker_id,
                    best_distance
                ))
                results.append((tile, best_worker.worker_id))
            else:
                results.append((tile, None))

        return results

    def get_attribution_summary(self) -> dict:
        """Resumo geral de atribuicoes."""
        total = len(self.attribution_log)
        by_worker = {}
        for _, _, wid, _ in self.attribution_log:
            by_worker[wid] = by_worker.get(wid, 0) + 1

        return {
            'total_attributions': total,
            'by_worker': by_worker
        }
