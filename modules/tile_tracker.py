"""
Modulo de tracking espacial de azulejos.
Gerencia candidatos, confirmacoes, analise de vizinhanca,
e distingue azulejos recem-colocados de pre-existentes.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
from scipy.spatial import KDTree
import config
from modules.detector import TileDetection


@dataclass
class ConfirmedTile:
    """Azulejo confirmado na memoria do sistema."""
    tile_id: int
    center: Tuple[int, int]
    polygon: np.ndarray
    confidence: float
    timestamp_confirmed: float      # Quando foi confirmado
    timestamp_first_seen: float     # Quando apareceu como candidato
    is_newly_placed: bool = True    # True = recem-colocado, False = pre-existente
    row_id: Optional[int] = None    # Fileira a que pertence
    worker_id: Optional[str] = None # Trabalhador que colocou
    width_px: float = 0.0
    height_px: float = 0.0

    # Vizinhos (preenchidos pelo tracker apos confirmacao)
    neighbor_left: Optional[int] = None
    neighbor_right: Optional[int] = None
    neighbor_above: Optional[int] = None
    neighbor_below: Optional[int] = None

    @property
    def neighbor_count(self):
        count = 0
        if self.neighbor_left is not None:
            count += 1
        if self.neighbor_right is not None:
            count += 1
        if self.neighbor_above is not None:
            count += 1
        if self.neighbor_below is not None:
            count += 1
        return count


@dataclass
class TileCandidate:
    """Candidato aguardando confirmacao."""
    center: Tuple[int, int]
    polygon: np.ndarray
    confidence: float
    detection_count: int
    first_seen: float
    last_seen: float
    width_px: float
    height_px: float


class TileTracker:
    """
    Gerencia o ciclo de vida dos azulejos:
    deteccao -> candidato -> confirmacao -> analise de vizinhanca -> classificacao.
    """

    def __init__(self):
        self.confirmed_tiles: List[ConfirmedTile] = []
        self.candidates: Dict[Tuple[int, int], TileCandidate] = {}
        self._next_tile_id = 0
        self._avg_tile_width_px = config.DISTANCIA_FALLBACK_PIXELS
        self._avg_tile_height_px = config.DISTANCIA_FALLBACK_PIXELS
        self._confirmed_kdtree = None
        self._confirmed_centers = []

    def reset(self):
        """Limpa todo o estado."""
        self.confirmed_tiles.clear()
        self.candidates.clear()
        self._next_tile_id = 0
        self._avg_tile_width_px = config.DISTANCIA_FALLBACK_PIXELS
        self._avg_tile_height_px = config.DISTANCIA_FALLBACK_PIXELS
        self._confirmed_kdtree = None
        self._confirmed_centers = []

    @property
    def proximity_threshold(self) -> float:
        """Distancia minima para considerar dois pontos como mesmo azulejo."""
        avg_dim = (self._avg_tile_width_px + self._avg_tile_height_px) / 2
        return avg_dim * config.DISTANCIA_FRACAO_TILE

    def update_avg_tile_size(self, detections: List[TileDetection]):
        """Atualiza tamanho medio dos azulejos baseado nas deteccoes."""
        if not detections:
            return
        widths = [d.width_px for d in detections]
        heights = [d.height_px for d in detections]
        # Media ponderada com valores anteriores para suavizar
        alpha = 0.3
        self._avg_tile_width_px = (1 - alpha) * self._avg_tile_width_px + alpha * np.mean(widths)
        self._avg_tile_height_px = (1 - alpha) * self._avg_tile_height_px + alpha * np.mean(heights)

    def _rebuild_kdtree(self):
        """Reconstroi KD-Tree dos azulejos confirmados."""
        if not self.confirmed_tiles:
            self._confirmed_kdtree = None
            self._confirmed_centers = []
            return
        self._confirmed_centers = [t.center for t in self.confirmed_tiles]
        self._confirmed_kdtree = KDTree(self._confirmed_centers)

    def _is_confirmed(self, center: Tuple[int, int]) -> bool:
        """Verifica se ja existe azulejo confirmado nessa posicao."""
        if self._confirmed_kdtree is None:
            return False
        dist, _ = self._confirmed_kdtree.query(center)
        return dist < self.proximity_threshold

    def _find_nearest_candidate(self, center: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """Encontra candidato mais proximo dentro do threshold."""
        if not self.candidates:
            return None
        cx, cy = center
        threshold = self.proximity_threshold
        best_dist = threshold
        best_key = None
        for key in self.candidates:
            kx, ky = key
            dist = np.sqrt((cx - kx)**2 + (cy - ky)**2)
            if dist < best_dist:
                best_dist = dist
                best_key = key
        return best_key

    def process_detections(self, detections: List[TileDetection],
                           elapsed_seconds: float) -> List[ConfirmedTile]:
        """
        Processa lista de deteccoes do frame atual.
        Retorna lista de azulejos RECEM confirmados neste frame.
        """
        self.update_avg_tile_size(detections)
        newly_confirmed = []

        for det in detections:
            center = det.center

            # 1. Ja esta confirmado? Pula.
            if self._is_confirmed(center):
                continue

            # 2. Ja e candidato existente?
            nearest_key = self._find_nearest_candidate(center)

            if nearest_key is not None:
                cand = self.candidates[nearest_key]
                cand.detection_count += 1
                cand.last_seen = elapsed_seconds
                cand.polygon = det.polygon
                cand.confidence = max(cand.confidence, det.confidence)

                # Atingiu threshold de confirmacao?
                if cand.detection_count >= config.CONFIRMACOES_NECESSARIAS:
                    tile = self._confirm_tile(cand, elapsed_seconds)
                    newly_confirmed.append(tile)
                    del self.candidates[nearest_key]
            else:
                # 3. Novo candidato
                self.candidates[center] = TileCandidate(
                    center=center,
                    polygon=det.polygon,
                    confidence=det.confidence,
                    detection_count=1,
                    first_seen=elapsed_seconds,
                    last_seen=elapsed_seconds,
                    width_px=det.width_px,
                    height_px=det.height_px
                )

        # Reconstruir KD-Tree se houve novos confirmados
        if newly_confirmed:
            self._rebuild_kdtree()
            # Atualizar vizinhos de TODOS os tiles (novos e antigos)
            self._update_all_neighbors()

        return newly_confirmed

    def _confirm_tile(self, candidate: TileCandidate,
                      elapsed_seconds: float) -> ConfirmedTile:
        """Promove candidato a azulejo confirmado."""
        tile_id = self._next_tile_id
        self._next_tile_id += 1

        tile = ConfirmedTile(
            tile_id=tile_id,
            center=candidate.center,
            polygon=candidate.polygon,
            confidence=candidate.confidence,
            timestamp_confirmed=elapsed_seconds,
            timestamp_first_seen=candidate.first_seen,
            width_px=candidate.width_px,
            height_px=candidate.height_px
        )

        self.confirmed_tiles.append(tile)
        return tile

    def _update_all_neighbors(self):
        """
        Atualiza relacoes de vizinhanca para todos os azulejos confirmados.
        Para cada azulejo, encontra o vizinho mais proximo em cada direcao.
        
        row_tolerance controla quanto de diferenca em Y e permitido para
        considerar dois azulejos como mesma fileira (vizinhos laterais).
        Valor mais baixo = fileiras mais estritas, menos mistura.
        """
        if len(self.confirmed_tiles) < 2:
            return

        x_threshold = self._avg_tile_width_px * config.NEIGHBOR_X_TOLERANCE
        y_threshold = self._avg_tile_height_px * config.NEIGHBOR_Y_TOLERANCE
        row_tolerance = self._avg_tile_height_px * config.ROW_GROUPING_Y_TOLERANCE

        # Lookup por tile_id para comparacoes
        tile_by_id = {t.tile_id: t for t in self.confirmed_tiles}

        # Reset
        for tile in self.confirmed_tiles:
            tile.neighbor_left = None
            tile.neighbor_right = None
            tile.neighbor_above = None
            tile.neighbor_below = None

        for i, tile_a in enumerate(self.confirmed_tiles):
            ax, ay = tile_a.center

            best_right_dist = x_threshold
            best_left_dist = x_threshold
            best_below_dist = y_threshold
            best_above_dist = y_threshold

            for j, tile_b in enumerate(self.confirmed_tiles):
                if i == j:
                    continue
                bx, by = tile_b.center
                dx = bx - ax
                dy = by - ay

                # Vizinho lateral (mesma fileira: diferenca Y pequena)
                if abs(dy) < row_tolerance:
                    if 0 < dx < best_right_dist:
                        best_right_dist = dx
                        tile_a.neighbor_right = tile_b.tile_id
                    elif 0 < -dx < best_left_dist:
                        best_left_dist = -dx
                        tile_a.neighbor_left = tile_b.tile_id

                # Vizinho vertical (mesma coluna: diferenca X pequena)
                if abs(dx) < row_tolerance:
                    if 0 < dy < best_below_dist:
                        best_below_dist = dy
                        tile_a.neighbor_below = tile_b.tile_id
                    elif 0 < -dy < best_above_dist:
                        best_above_dist = -dy
                        tile_a.neighbor_above = tile_b.tile_id

    def classify_newly_placed(self, tile: ConfirmedTile) -> bool:
        """
        Determina se um azulejo e recem-colocado ou pre-existente (estava ocluso).

        Regras:
        1. AQUECIMENTO: Qualquer azulejo confirmado nos primeiros N segundos
           e automaticamente pre-existente (ja estava la quando a camera ligou).
        2. TEMPORAL: Apos o aquecimento, analisa quantos vizinhos ja existiam
           ANTES deste azulejo. Se 2+ vizinhos ja estavam confirmados,
           este azulejo estava escondido (pre-existente).
        3. Se 0 ou 1 vizinho anterior: esta na borda de uma sequencia em
           crescimento = recem-colocado.
        """
        # Regra 1: periodo de aquecimento
        if tile.timestamp_confirmed <= config.WARMUP_SECONDS:
            tile.is_newly_placed = False
            return False

        # Regra 2: sem vizinhos = isolado ou primeiro da fileira apos warmup
        if tile.neighbor_count == 0:
            tile.is_newly_placed = True
            return True

        # Regra 3: contar vizinhos que foram confirmados ANTES deste azulejo
        neighbors_before = 0
        neighbor_ids = [
            tile.neighbor_left,
            tile.neighbor_right,
            tile.neighbor_above,
            tile.neighbor_below
        ]

        for nid in neighbor_ids:
            if nid is None:
                continue
            neighbor = self.get_tile_by_id(nid)
            if neighbor is None:
                continue
            # Vizinho confirmado pelo menos 0.5s antes deste tile
            if neighbor.timestamp_confirmed < tile.timestamp_confirmed - 0.5:
                neighbors_before += 1

        # 2+ vizinhos anteriores: estava escondido, pre-existente
        if neighbors_before >= 2:
            tile.is_newly_placed = False
            return False

        # 0 ou 1 vizinho anterior: borda da sequencia = recem-colocado
        tile.is_newly_placed = True
        return True

    def cleanup_expired_candidates(self, elapsed_seconds: float) -> int:
        """Remove candidatos que nao foram vistos recentemente. Retorna quantidade removida."""
        to_remove = [
            key for key, cand in self.candidates.items()
            if elapsed_seconds - cand.last_seen > config.TIMEOUT_CANDIDATO_SEGUNDOS
        ]
        for key in to_remove:
            del self.candidates[key]
        return len(to_remove)

    def get_tile_by_id(self, tile_id: int) -> Optional[ConfirmedTile]:
        """Busca azulejo por ID."""
        for tile in self.confirmed_tiles:
            if tile.tile_id == tile_id:
                return tile
        return None

    @property
    def total_confirmed(self) -> int:
        return len(self.confirmed_tiles)

    @property
    def total_newly_placed(self) -> int:
        return sum(1 for t in self.confirmed_tiles if t.is_newly_placed)

    @property
    def total_candidates(self) -> int:
        return len(self.candidates)

    @property
    def avg_tile_width_px(self) -> float:
        return self._avg_tile_width_px

    @property
    def avg_tile_height_px(self) -> float:
        return self._avg_tile_height_px