"""
Modulo de anotacao visual.
Desenha azulejos, candidatos, fileiras, trabalhadores e informacoes no frame.
"""

import cv2
import numpy as np
from typing import List, Dict, Optional
import config
from modules.tile_tracker import TileTracker, ConfirmedTile, TileCandidate
from modules.row_analyzer import RowAnalyzer
from modules.person_tracker import PersonTracker, TrackedWorker


class FrameAnnotator:
    """
    Desenha todas as anotacoes visuais no frame de video.
    """

    def annotate(self, frame: np.ndarray,
                 tile_tracker: TileTracker,
                 row_analyzer: RowAnalyzer,
                 person_tracker: PersonTracker,
                 metrics_data: dict) -> np.ndarray:
        """Aplica todas as anotacoes e retorna frame anotado."""
        annotated = frame.copy()

        self._draw_wall_boundaries(annotated, row_analyzer)
        self._draw_confirmed_tiles(annotated, tile_tracker)
        self._draw_candidates(annotated, tile_tracker)
        self._draw_row_labels(annotated, row_analyzer, tile_tracker)
        self._draw_workers(annotated, person_tracker)
        self._draw_attribution_lines(annotated, tile_tracker, person_tracker)
        self._draw_info_overlay(annotated, metrics_data)

        return annotated

    def _draw_confirmed_tiles(self, frame: np.ndarray, tracker: TileTracker):
        """Desenha azulejos confirmados com marcacao minima para nao interferir na deteccao."""
        for tile in tracker.confirmed_tiles:
            if tile.is_newly_placed:
                color = config.COLOR_TILE_NEW
            else:
                color = config.COLOR_TILE_CONFIRMED

            # Linha fina (1px) para nao cobrir azulejos vizinhos
            cv2.polylines(frame, [tile.polygon], True, color, 1, cv2.LINE_AA)

            # Pequeno ponto no centro em vez de texto pesado
            cv2.circle(frame, tile.center, 2, color, -1)

    def _draw_candidates(self, frame: np.ndarray, tracker: TileTracker):
        """Desenha candidatos com marcacao minima."""
        for center, cand in tracker.candidates.items():
            cv2.polylines(frame, [cand.polygon], True, config.COLOR_TILE_CANDIDATE, 1, cv2.LINE_AA)
            cv2.circle(frame, center, 2, config.COLOR_TILE_CANDIDATE, -1)

    def _draw_row_labels(self, frame: np.ndarray,
                         row_analyzer: RowAnalyzer,
                         tile_tracker: TileTracker):
        """
        Desenha fileiras seguindo o angulo real dos azulejos.
        Labels abreviados e minimos para nao tampar a area.
        """
        for row_id, row in row_analyzer.rows.items():
            if not row.ordered_centers or len(row.ordered_centers) < 2:
                continue

            if row.is_complete:
                color = config.COLOR_ROW_COMPLETE
            else:
                color = (120, 120, 120)

            # Linha seguindo os centros reais
            centers = row.ordered_centers
            for i in range(len(centers) - 1):
                cv2.line(frame, centers[i], centers[i + 1], color, 1, cv2.LINE_AA)

            # Marcador pequeno nos extremos
            cv2.circle(frame, centers[0], 3, color, -1, cv2.LINE_AA)
            cv2.circle(frame, centers[-1], 3, color, -1, cv2.LINE_AA)

            # Label compacto posicionado fora da area (a esquerda do primeiro azulejo)
            expected = row_analyzer.expected_tiles_per_row
            if expected > 0 and row.is_complete:
                label = "%d" % row.tile_count
            elif expected > 0:
                label = "%d/%d" % (row.tile_count, expected)
            else:
                label = "%d" % row.tile_count

            lx = centers[0][0] - 25
            ly = centers[0][1]
            self._put_text_bg(frame, label, (lx, ly), scale=0.3, color=color)

    def _draw_workers(self, frame: np.ndarray, person_tracker: PersonTracker):
        """Desenha bounding boxes dos trabalhadores com labels compactos."""
        for worker in person_tracker.get_active_workers():
            x1, y1, x2, y2 = worker.current_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_PERSON_BOX, 1)

            # Label compacto: "W1:3" = Worker 1, 3 azulejos
            short_id = worker.worker_id.replace("W0", "W").replace("W0", "W")
            if worker.tiles_attributed > 0:
                label = "%s:%d" % (short_id, worker.tiles_attributed)
            else:
                label = short_id
            self._put_text_bg(frame, label, (x1, y1 - 3),
                              scale=0.3, color=config.COLOR_PERSON_BOX)

    def _draw_attribution_lines(self, frame: np.ndarray,
                                tile_tracker: TileTracker,
                                person_tracker: PersonTracker):
        """Desenha linhas conectando azulejos recem-colocados aos trabalhadores."""
        for tile in tile_tracker.confirmed_tiles:
            if tile.worker_id and tile.is_newly_placed:
                worker = person_tracker.get_worker(tile.worker_id)
                if worker and worker.is_active:
                    cv2.line(frame, tile.center, worker.current_center,
                             config.COLOR_ATTRIBUTION_LINE, 1, cv2.LINE_AA)

    def _draw_wall_boundaries(self, frame: np.ndarray, row_analyzer: RowAnalyzer):
        """Desenha limites detectados da parede somente na area dos azulejos."""
        wb = row_analyzer.wall_boundary

        # So desenha se tiver limites verticais tambem (area dos azulejos)
        if wb.top_y is None or wb.bottom_y is None:
            return

        top = int(wb.top_y) - 15
        bottom = int(wb.bottom_y) + 15

        if wb.left_x is not None:
            x = int(wb.left_x)
            cv2.line(frame, (x, top), (x, bottom), config.COLOR_WALL_EDGE, 1, cv2.LINE_AA)

        if wb.right_x is not None:
            x = int(wb.right_x)
            cv2.line(frame, (x, top), (x, bottom), config.COLOR_WALL_EDGE, 1, cv2.LINE_AA)

    def _draw_info_overlay(self, frame: np.ndarray, metrics_data: dict):
        """Desenha painel compacto de informacoes no canto do frame."""
        h, w = frame.shape[:2]

        lines = [
            "C:%d N:%d" % (
                metrics_data.get('total_confirmed', 0),
                metrics_data.get('total_newly_placed', 0)
            ),
            "F:%d/%d V:%.0f/h" % (
                metrics_data.get('complete_rows', 0),
                metrics_data.get('total_rows', 0),
                metrics_data.get('current_per_hour', 0)
            ),
        ]

        y_offset = 15
        padding = 4
        max_width = 0
        font_scale = 0.35
        line_height = 14

        for line in lines:
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            max_width = max(max_width, tw)

        overlay = frame.copy()
        cv2.rectangle(overlay, (w - max_width - 2 * padding - 6, 2),
                       (w - 2, y_offset + len(lines) * line_height + padding),
                       (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        for i, line in enumerate(lines):
            y = y_offset + i * line_height
            cv2.putText(frame, line, (w - max_width - padding - 3, y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, config.COLOR_TEXT, 1,
                        cv2.LINE_AA)

    def _put_text_bg(self, frame, text, org, scale=0.3, color=(255, 255, 255)):
        """Escreve texto com fundo escuro compacto."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = org
        cv2.rectangle(frame, (x - 1, y - th - 1), (x + tw + 1, y + baseline + 1),
                       config.COLOR_TEXT_BG, -1)
        cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    def _draw_dashed_line(self, frame, pt1, pt2, color, thickness=1, dash_length=8):
        """Desenha linha tracejada."""
        x1, y1 = pt1
        x2, y2 = pt2
        dist = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        if dist < 1:
            return
        dx = (x2 - x1) / dist
        dy = (y2 - y1) / dist
        num_dashes = int(dist / (dash_length * 2))

        for i in range(num_dashes):
            start_x = int(x1 + dx * i * dash_length * 2)
            start_y = int(y1 + dy * i * dash_length * 2)
            end_x = int(start_x + dx * dash_length)
            end_y = int(start_y + dy * dash_length)
            cv2.line(frame, (start_x, start_y), (end_x, end_y),
                     color, thickness, cv2.LINE_AA)