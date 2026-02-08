"""
Modulo de metricas.
Calcula todos os indicadores de produtividade, progresso e estimativas.
"""

import numpy as np
from collections import deque
from typing import Dict, Optional
import config
from modules.tile_tracker import TileTracker
from modules.row_analyzer import RowAnalyzer
from modules.person_tracker import PersonTracker


def format_seconds(seconds: float) -> str:
    """Formata segundos em string legivel."""
    if seconds <= 0:
        return "00h 00m 00s"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return "%02dh %02dm %02ds" % (h, m, s)


def format_clock_time(seconds_from_now: float) -> str:
    """Formata estimativa como duracao."""
    if seconds_from_now <= 0:
        return "Concluido"
    h = int(seconds_from_now // 3600)
    m = int((seconds_from_now % 3600) // 60)
    if h > 0:
        return "%dh %02dmin" % (h, m)
    return "%dmin" % m


class MetricsCalculator:
    """
    Agrega dados de todos os modulos e calcula metricas consolidadas.
    """

    def __init__(self):
        self.history_timeline = deque(maxlen=config.HISTORICO_MAX_REGISTROS)
        self._start_time = 0.0

    def reset(self):
        self.history_timeline.clear()
        self._start_time = 0.0

    def record_snapshot(self, elapsed_seconds: float, total_confirmed: int,
                        total_newly_placed: int):
        """Registra ponto no historico."""
        self.history_timeline.append((
            elapsed_seconds,
            total_confirmed,
            total_newly_placed
        ))

    def calculate(self, tile_tracker: TileTracker,
                  row_analyzer: RowAnalyzer,
                  person_tracker: PersonTracker,
                  elapsed_seconds: float,
                  detections_this_frame: int,
                  frame_count: int) -> dict:
        """
        Calcula todas as metricas e retorna dicionario completo para o frontend.
        """
        total_confirmed = tile_tracker.total_confirmed
        total_newly_placed = tile_tracker.total_newly_placed
        total_candidates = tile_tracker.total_candidates
        total_pre_existing = total_confirmed - total_newly_placed

        # ------------------------------------------------------------------
        # Progresso geral
        # ------------------------------------------------------------------
        area_total_m2 = total_confirmed * config.TILE_REAL_AREA_M2
        area_newly_placed_m2 = total_newly_placed * config.TILE_REAL_AREA_M2
        progress_pct = 0
        if config.TOTAL_ESTIMADO_AZULEJOS > 0:
            progress_pct = round(
                (total_confirmed / config.TOTAL_ESTIMADO_AZULEJOS) * 100
            )

        # ------------------------------------------------------------------
        # Velocidades (baseadas apenas em azulejos RECEM-COLOCADOS)
        # ------------------------------------------------------------------
        # Media historica
        if elapsed_seconds > 10:
            avg_per_hour = (total_newly_placed / elapsed_seconds) * 3600
        else:
            avg_per_hour = 0.0

        # Velocidade atual (janela de 5 minutos)
        current_per_hour = self._calc_window_speed(
            elapsed_seconds,
            config.JANELA_VELOCIDADE_SEGUNDOS,
            use_newly_placed=True
        )

        # Azulejos na ultima hora
        tiles_last_hour = self._calc_window_count(
            elapsed_seconds, 3600, use_newly_placed=True
        )

        # ------------------------------------------------------------------
        # Fileiras
        # ------------------------------------------------------------------
        total_rows = row_analyzer.total_rows
        complete_rows = row_analyzer.complete_rows
        avg_row_duration = row_analyzer.get_avg_row_duration()
        rows_last_hour = row_analyzer.get_rows_completed_last_hour(elapsed_seconds)
        rows_summary = row_analyzer.get_rows_summary()
        expected_tiles_per_row = row_analyzer.expected_tiles_per_row

        # Estimativa de tempo baseada em fileiras
        estimated_row_total_time = row_analyzer.get_estimated_total_row_time()

        # ------------------------------------------------------------------
        # Previsao de termino
        # ------------------------------------------------------------------
        remaining = max(0, config.TOTAL_ESTIMADO_AZULEJOS - total_confirmed)

        if remaining <= 0:
            estimated_completion = "Concluido"
            estimated_seconds_remaining = 0
        elif current_per_hour > 1:
            hours_remaining = remaining / current_per_hour
            estimated_seconds_remaining = hours_remaining * 3600
            estimated_completion = format_clock_time(estimated_seconds_remaining)
        elif avg_per_hour > 1:
            hours_remaining = remaining / avg_per_hour
            estimated_seconds_remaining = hours_remaining * 3600
            estimated_completion = format_clock_time(estimated_seconds_remaining)
        else:
            estimated_completion = "Aguardando dados..."
            estimated_seconds_remaining = 0

        # ------------------------------------------------------------------
        # Trabalhadores
        # ------------------------------------------------------------------
        workers_summary = person_tracker.get_workers_summary()
        active_workers = len(person_tracker.get_active_workers())

        # ------------------------------------------------------------------
        # Conversao pixel -> metro
        # ------------------------------------------------------------------
        scale_info = {}
        if tile_tracker.avg_tile_width_px > 10:
            px_per_meter_x = tile_tracker.avg_tile_width_px / config.TILE_REAL_WIDTH_M
            px_per_meter_y = tile_tracker.avg_tile_height_px / config.TILE_REAL_HEIGHT_M
            scale_info = {
                'px_per_meter_x': round(px_per_meter_x, 1),
                'px_per_meter_y': round(px_per_meter_y, 1),
                'avg_tile_width_px': round(tile_tracker.avg_tile_width_px, 1),
                'avg_tile_height_px': round(tile_tracker.avg_tile_height_px, 1)
            }

        # ------------------------------------------------------------------
        # Qualidade do sistema
        # ------------------------------------------------------------------
        candidate_conversion_rate = 0.0
        if total_confirmed > 0 and total_candidates + total_confirmed > 0:
            candidate_conversion_rate = (
                total_confirmed / (total_candidates + total_confirmed)
            ) * 100

        # ------------------------------------------------------------------
        # Resultado consolidado
        # ------------------------------------------------------------------
        return {
            # Progresso
            'total_confirmed': total_confirmed,
            'total_newly_placed': total_newly_placed,
            'total_pre_existing': total_pre_existing,
            'total_candidates': total_candidates,
            'total_estimated': config.TOTAL_ESTIMADO_AZULEJOS,
            'progress_pct': progress_pct,
            'remaining_tiles': remaining,
            'area_total_m2': round(area_total_m2, 2),
            'area_newly_placed_m2': round(area_newly_placed_m2, 2),

            # Velocidade
            'current_per_hour': round(current_per_hour, 1),
            'avg_per_hour': round(avg_per_hour, 1),
            'tiles_last_hour': tiles_last_hour,
            'target_per_hour': config.META_AZULEJOS_POR_HORA,

            # Tempo
            'elapsed_time': format_seconds(elapsed_seconds),
            'elapsed_seconds': round(elapsed_seconds, 1),
            'estimated_completion': estimated_completion,
            'estimated_seconds_remaining': round(estimated_seconds_remaining, 1),

            # Fileiras
            'total_rows': total_rows,
            'complete_rows': complete_rows,
            'avg_row_duration_seconds': round(avg_row_duration, 1),
            'avg_row_duration_str': format_seconds(avg_row_duration),
            'rows_last_hour': rows_last_hour,
            'expected_tiles_per_row': expected_tiles_per_row,
            'estimated_total_row_time': round(estimated_row_total_time, 1),
            'rows_summary': rows_summary,

            # Trabalhadores
            'active_workers': active_workers,
            'workers_summary': workers_summary,

            # Sistema
            'frame_count': frame_count,
            'detections_this_frame': detections_this_frame,
            'yolo_confidence': config.YOLO_TILE_CONFIDENCE,
            'candidate_conversion_rate': round(candidate_conversion_rate, 1),
            'scale_info': scale_info,

            # Limites da parede
            'wall_boundary': {
                'left_x': row_analyzer.wall_boundary.left_x,
                'right_x': row_analyzer.wall_boundary.right_x,
                'top_y': row_analyzer.wall_boundary.top_y,
                'bottom_y': row_analyzer.wall_boundary.bottom_y
            }
        }

    def _calc_window_speed(self, elapsed_seconds: float,
                           window_seconds: float,
                           use_newly_placed: bool = True) -> float:
        """Calcula velocidade em azulejos/hora dentro de uma janela temporal."""
        if elapsed_seconds < 30:
            return 0.0

        cutoff = elapsed_seconds - window_seconds
        idx = 2 if use_newly_placed else 1  # indice no tuple do historico

        start_count = 0
        for entry in self.history_timeline:
            if entry[0] >= cutoff:
                start_count = entry[idx]
                break

        current_count = 0
        if self.history_timeline:
            current_count = self.history_timeline[-1][idx]

        delta = current_count - start_count
        actual_window = min(elapsed_seconds, window_seconds)

        if actual_window < 30:
            return 0.0

        return (delta / actual_window) * 3600

    def _calc_window_count(self, elapsed_seconds: float,
                           window_seconds: float,
                           use_newly_placed: bool = True) -> int:
        """Conta azulejos adicionados dentro de uma janela temporal."""
        cutoff = elapsed_seconds - window_seconds
        idx = 2 if use_newly_placed else 1

        start_count = 0
        for entry in self.history_timeline:
            if entry[0] >= cutoff:
                start_count = entry[idx]
                break

        current_count = 0
        if self.history_timeline:
            current_count = self.history_timeline[-1][idx]

        return max(0, current_count - start_count)