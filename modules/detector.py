"""
Modulo de deteccao.
Responsavel por executar inferencia YOLO para azulejos (OBB) e pessoas (bbox padrao).
"""

import numpy as np
from ultralytics import YOLO
from dataclasses import dataclass, field
from typing import List, Optional
import config


@dataclass
class TileDetection:
    """Resultado de uma deteccao de azulejo."""
    center_x: int
    center_y: int
    polygon: np.ndarray        # Poligono OBB (4 pontos)
    confidence: float
    width_px: float            # Largura estimada em pixels
    height_px: float           # Altura estimada em pixels

    @property
    def center(self):
        return (self.center_x, self.center_y)


@dataclass
class PersonDetection:
    """Resultado de uma deteccao de pessoa."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    track_id: Optional[int] = None  # ID de tracking se disponivel

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def bottom_center(self):
        """Ponto inferior central - mais proximo do chao/parede."""
        return ((self.x1 + self.x2) // 2, self.y2)

    @property
    def bbox(self):
        return (self.x1, self.y1, self.x2, self.y2)


class Detector:
    """
    Gerencia modelos YOLO e executa deteccoes.
    """

    def __init__(self):
        self.tile_model = None
        self.person_model = None
        self._tile_model_loaded = False
        self._person_model_loaded = False

    def load_models(self):
        """Carrega ambos os modelos YOLO."""
        # Modelo de azulejos (OBB)
        try:
            self.tile_model = YOLO(config.YOLO_TILE_MODEL_PATH)
            self._tile_model_loaded = True
            print("[Detector] Modelo de azulejos carregado: %s" % config.YOLO_TILE_MODEL_PATH)
        except Exception as e:
            print("[Detector] ERRO ao carregar modelo de azulejos: %s" % e)
            raise

        # Modelo de pessoas
        try:
            self.person_model = YOLO(config.YOLO_PERSON_MODEL_PATH)
            self._person_model_loaded = True
            print("[Detector] Modelo de pessoas carregado: %s" % config.YOLO_PERSON_MODEL_PATH)
        except Exception as e:
            print("[Detector] AVISO: Modelo de pessoas nao carregado: %s" % e)
            print("[Detector] Sistema funcionara sem tracking de pessoas.")

    def detect_tiles(self, frame: np.ndarray) -> List[TileDetection]:
        """
        Detecta azulejos no frame usando OBB.
        Retorna lista de TileDetection.
        """
        if not self._tile_model_loaded:
            return []

        results = self.tile_model(frame, conf=config.YOLO_TILE_CONFIDENCE, verbose=False)
        detections = []

        if not hasattr(results[0], 'obb') or results[0].obb is None:
            return detections

        obb_coords = results[0].obb.xyxyxyxy.cpu().numpy().astype(int)
        confs = results[0].obb.conf.cpu().numpy()

        for i, poly in enumerate(obb_coords):
            cx = int(np.mean(poly[:, 0]))
            cy = int(np.mean(poly[:, 1]))

            # Calcular dimensoes do OBB
            # Distancia entre pontos consecutivos do poligono
            d1 = np.linalg.norm(poly[0] - poly[1])
            d2 = np.linalg.norm(poly[1] - poly[2])
            width_px = max(d1, d2)
            height_px = min(d1, d2)

            detections.append(TileDetection(
                center_x=cx,
                center_y=cy,
                polygon=poly,
                confidence=confs[i],
                width_px=width_px,
                height_px=height_px
            ))

        return detections

    def detect_persons(self, frame: np.ndarray) -> List[PersonDetection]:
        """
        Detecta pessoas no frame.
        Retorna lista de PersonDetection.
        """
        if not self._person_model_loaded:
            return []

        results = self.person_model(
            frame,
            conf=config.YOLO_PERSON_CONFIDENCE,
            classes=[config.PERSON_CLASS_ID],
            verbose=False
        )
        detections = []

        if results[0].boxes is None:
            return detections

        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        confs = results[0].boxes.conf.cpu().numpy()

        for i, box in enumerate(boxes):
            detections.append(PersonDetection(
                x1=int(box[0]),
                y1=int(box[1]),
                x2=int(box[2]),
                y2=int(box[3]),
                confidence=confs[i]
            ))

        return detections

    def get_avg_tile_size_px(self, detections: List[TileDetection]) -> tuple:
        """
        Calcula tamanho medio dos azulejos detectados em pixels.
        Retorna (avg_width, avg_height). Se nao houver deteccoes, retorna None.
        """
        if not detections:
            return None
        avg_w = np.mean([d.width_px for d in detections])
        avg_h = np.mean([d.height_px for d in detections])
        return (avg_w, avg_h)
