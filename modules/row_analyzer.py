"""
Modulo de analise de fileiras.

Constroi fileiras caminhando de vizinho em vizinho (esquerda/direita)
a partir dos azulejos confirmados. Um azulejo sem vizinho a esquerda
e o inicio da fileira; sem vizinho a direita e o fim.
A contagem e feita percorrendo a cadeia inteira.
A linha segue o angulo real dos centros dos azulejos.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from collections import Counter
import config
from modules.tile_tracker import ConfirmedTile


@dataclass
class TileRow:
    """Representa uma fileira de azulejos."""
    row_id: int
    tile_ids: List[int] = field(default_factory=list)
    # Centros ordenados da esquerda para a direita (para desenhar a linha no angulo real)
    ordered_centers: List[Tuple[int, int]] = field(default_factory=list)
    leftmost_center: Tuple[int, int] = (0, 0)
    rightmost_center: Tuple[int, int] = (0, 0)
    timestamp_first_tile: float = 0.0
    timestamp_last_tile: float = 0.0
    is_complete: bool = False
    completion_time_seconds: float = 0.0

    @property
    def tile_count(self) -> int:
        return len(self.tile_ids)

    @property
    def duration_seconds(self) -> float:
        if self.tile_count < 2:
            return 0.0
        return self.timestamp_last_tile - self.timestamp_first_tile

    @property
    def tiles_per_minute(self) -> float:
        dur = self.duration_seconds
        if dur < 1:
            return 0.0
        return (self.tile_count / dur) * 60


class RowAnalyzer:
    """
    Constroi fileiras percorrendo cadeias de vizinhos esquerda/direita.

    Algoritmo:
    1. Encontra todos os azulejos que NAO tem vizinho a esquerda (inicio de cadeia).
    2. Para cada inicio, caminha para a direita contando azulejos ate encontrar
       um sem vizinho a direita (fim da cadeia).
    3. Essa cadeia e uma fileira. A contagem e exata.
    4. A moda das contagens define o padrao de fileira completa.
    """

    def __init__(self):
        self.rows: Dict[int, TileRow] = {}
        self._next_row_id = 0
        self._tile_to_row: Dict[int, int] = {}
        self._expected_tiles_per_row: int = 0

    def reset(self):
        self.rows.clear()
        self._next_row_id = 0
        self._tile_to_row.clear()
        self._expected_tiles_per_row = 0

    @property
    def expected_tiles_per_row(self) -> int:
        return self._expected_tiles_per_row

    def analyze(self, confirmed_tiles: List[ConfirmedTile],
                avg_tile_height_px: float, avg_tile_width_px: float):
        """
        Reconstroi todas as fileiras a partir das cadeias de vizinhos.
        """
        if not confirmed_tiles:
            return

        tile_by_id = {t.tile_id: t for t in confirmed_tiles}

        # 1. Encontrar todos os inicios de cadeia (sem vizinho a esquerda)
        chain_starts = []
        for t in confirmed_tiles:
            if t.neighbor_left is None:
                chain_starts.append(t)

        # 2. Percorrer cada cadeia
        visited = set()
        self.rows.clear()
        self._tile_to_row.clear()
        self._next_row_id = 0

        for start_tile in chain_starts:
            if start_tile.tile_id in visited:
                continue

            # Caminhar para a direita
            chain_ids = []
            chain_centers = []
            current = start_tile

            while current is not None:
                if current.tile_id in visited:
                    break
                visited.add(current.tile_id)
                chain_ids.append(current.tile_id)
                chain_centers.append(current.center)

                # Proximo a direita
                if current.neighbor_right is not None:
                    current = tile_by_id.get(current.neighbor_right)
                else:
                    current = None

            # Fileira precisa ter pelo menos MIN_TILES_PER_ROW azulejos
            if len(chain_ids) < config.MIN_TILES_PER_ROW:
                continue

            # Pegar timestamps
            chain_tiles = [tile_by_id[tid] for tid in chain_ids]
            ts_first = min(t.timestamp_confirmed for t in chain_tiles)
            ts_last = max(t.timestamp_confirmed for t in chain_tiles)

            row = TileRow(
                row_id=self._next_row_id,
                tile_ids=chain_ids,
                ordered_centers=chain_centers,
                leftmost_center=chain_centers[0],
                rightmost_center=chain_centers[-1],
                timestamp_first_tile=ts_first,
                timestamp_last_tile=ts_last
            )

            # Atribuir row_id aos tiles
            for tid in chain_ids:
                tile_by_id[tid].row_id = row.row_id
                self._tile_to_row[tid] = row.row_id

            self.rows[row.row_id] = row
            self._next_row_id += 1

        # 3. Calcular padrao (moda)
        self._calculate_expected_per_row()

        # 4. Verificar completude
        self._check_row_completion()

    def _calculate_expected_per_row(self):
        """
        Calcula a quantidade esperada por fileira usando a MODA.
        A moda e a contagem que aparece com mais frequencia.
        Se varias fileiras tem 13 azulejos, o padrao e 13.
        Precisa de pelo menos 2 fileiras para estabelecer padrao.
        """
        if len(self.rows) < 2:
            if len(self.rows) == 1:
                only_row = list(self.rows.values())[0]
                self._expected_tiles_per_row = only_row.tile_count
            else:
                self._expected_tiles_per_row = 0
            return

        counts = [row.tile_count for row in self.rows.values()]
        counter = Counter(counts)
        mode_count, mode_freq = counter.most_common(1)[0]

        if mode_freq >= 2:
            self._expected_tiles_per_row = mode_count
        else:
            self._expected_tiles_per_row = max(counts)

    def _check_row_completion(self):
        """
        Fileira completa = atingiu a quantidade esperada pela moda.
        """
        if self._expected_tiles_per_row <= 0:
            return

        for row in self.rows.values():
            if row.is_complete:
                continue

            if row.tile_count >= self._expected_tiles_per_row:
                row.is_complete = True
                row.completion_time_seconds = row.duration_seconds
                print("[RowAnalyzer] Fileira %d COMPLETA: %d/%d azulejos em %.1fs" % (
                    row.row_id, row.tile_count, self._expected_tiles_per_row,
                    row.duration_seconds
                ))

    def get_row_for_tile(self, tile_id: int) -> Optional[TileRow]:
        row_id = self._tile_to_row.get(tile_id)
        if row_id is not None:
            return self.rows.get(row_id)
        return None

    def get_avg_row_duration(self) -> float:
        complete = [r for r in self.rows.values() if r.is_complete and r.duration_seconds > 0]
        if not complete:
            return 0.0
        return np.mean([r.duration_seconds for r in complete])

    def get_estimated_total_row_time(self) -> float:
        avg = self.get_avg_row_duration()
        if avg <= 0:
            return 0.0
        return avg * len(self.rows)

    def get_rows_completed_last_hour(self, current_elapsed: float) -> int:
        cutoff = current_elapsed - 3600
        return sum(
            1 for r in self.rows.values()
            if r.is_complete and r.timestamp_last_tile >= cutoff
        )

    @property
    def total_rows(self) -> int:
        return len(self.rows)

    @property
    def complete_rows(self) -> int:
        return sum(1 for r in self.rows.values() if r.is_complete)

    @property
    def wall_boundary(self):
        """Compatibilidade com annotator."""
        class _WB:
            left_x = None
            right_x = None
            top_y = None
            bottom_y = None
        wb = _WB()
        if not self.rows:
            return wb
        all_left = [r.leftmost_center[0] for r in self.rows.values()]
        all_right = [r.rightmost_center[0] for r in self.rows.values()]
        all_y = []
        for r in self.rows.values():
            for c in r.ordered_centers:
                all_y.append(c[1])
        if all_left:
            wb.left_x = min(all_left)
            wb.right_x = max(all_right)
        if all_y:
            wb.top_y = min(all_y)
            wb.bottom_y = max(all_y)
        return wb

    def get_rows_summary(self) -> List[dict]:
        expected = self._expected_tiles_per_row
        summary = []
        for row_id in sorted(self.rows.keys()):
            row = self.rows[row_id]
            summary.append({
                'row_id': row.row_id,
                'tile_count': row.tile_count,
                'expected_count': expected,
                'is_complete': row.is_complete,
                'completion_pct': round((row.tile_count / expected) * 100) if expected > 0 else 0,
                'duration_seconds': round(row.duration_seconds, 1),
                'tiles_per_minute': round(row.tiles_per_minute, 2),
                'leftmost': list(row.leftmost_center),
                'rightmost': list(row.rightmost_center)
            })
        return summary