"""
Modulo de deteccao alternativo usando Grounding DINO (zero-shot).

Substitui o YOLO OBB treinado por um detector que usa prompts de texto.
Nao precisa de modelo treinado - detecta azulejos a partir da descricao.

Vantagens:
- Nao confunde legendas/marcacoes com azulejos reais
- Nao precisa de dataset de treinamento
- Funciona com qualquer tipo de azulejo

Desvantagens:
- Mais lento que YOLO (~3-5x)
- Requer mais VRAM (~2GB para o modelo tiny)
- Bounding boxes alinhados (nao rotacionados como OBB)

Instalacao:
    pip install transformers torch torchvision

O modelo e baixado automaticamente do HuggingFace na primeira execucao (~350MB).
"""

import numpy as np
import torch
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import config


# ===========================================================================
# Dataclasses (mesma interface do detector YOLO para compatibilidade)
# ===========================================================================

@dataclass
class TileDetection:
    """Resultado de uma deteccao de azulejo."""
    center_x: int
    center_y: int
    polygon: np.ndarray        # 4 pontos do bbox como poligono
    confidence: float
    width_px: float
    height_px: float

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
    track_id: Optional[int] = None

    @property
    def center(self):
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def bottom_center(self):
        return ((self.x1 + self.x2) // 2, self.y2)

    @property
    def bbox(self):
        return (self.x1, self.y1, self.x2, self.y2)


# ===========================================================================
# Configuracoes especificas do Grounding DINO
# ===========================================================================

# Modelo disponivel no HuggingFace (baixa automaticamente)
# "IDEA-Research/grounding-dino-tiny"  = ~350MB, mais rapido
# "IDEA-Research/grounding-dino-base"  = ~900MB, mais preciso
GDINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"

# Prompt de texto para detectar azulejos.
# Separar categorias com ponto final.
# Teste diferentes prompts para seu cenario:
GDINO_TILE_PROMPT = "ceramic tile . wall tile ."

# Prompt para detectar pessoas
GDINO_PERSON_PROMPT = "person . worker ."

# Thresholds do Grounding DINO
GDINO_BOX_THRESHOLD = 0.35      # Confianca minima para aceitar uma bbox
GDINO_TEXT_THRESHOLD = 0.25     # Similaridade minima com o texto

# Se True, usa GDINO tambem para pessoas.
# Se False, usa YOLOv8n para pessoas (mais rapido e preciso para pessoas).
GDINO_DETECT_PERSONS = False


class DetectorGDINO:
    """
    Detector baseado em Grounding DINO (zero-shot).
    Mesma interface do Detector YOLO para drop-in replacement.
    """

    def __init__(self):
        self._tile_model_loaded = False
        self._person_model_loaded = False
        self._processor = None
        self._model = None
        self._person_model = None  # YOLO para pessoas (opcional)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._avg_confirmed_area = 0

    def load_models(self):
        """Carrega Grounding DINO e opcionalmente YOLO para pessoas."""
        print("[GDINO] Carregando Grounding DINO: %s" % GDINO_MODEL_ID)
        print("[GDINO] Device: %s" % self._device)

        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

            self._processor = AutoProcessor.from_pretrained(GDINO_MODEL_ID)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                GDINO_MODEL_ID
            ).to(self._device)
            self._model.eval()
            self._tile_model_loaded = True
            print("[GDINO] Modelo carregado com sucesso.")
            print("[GDINO] Prompt azulejos: '%s'" % GDINO_TILE_PROMPT)

        except ImportError:
            print("[GDINO] ERRO: transformers nao instalado.")
            print("[GDINO] Execute: pip install transformers torch torchvision")
            raise
        except Exception as e:
            print("[GDINO] ERRO ao carregar modelo: %s" % e)
            raise

        # Modelo de pessoas
        if GDINO_DETECT_PERSONS:
            self._person_model_loaded = self._tile_model_loaded
            print("[GDINO] Usando GDINO tambem para detectar pessoas.")
        else:
            try:
                from ultralytics import YOLO
                self._person_model = YOLO(config.YOLO_PERSON_MODEL_PATH)
                self._person_model_loaded = True
                print("[GDINO] YOLO para pessoas: %s" % config.YOLO_PERSON_MODEL_PATH)
            except Exception as e:
                print("[GDINO] AVISO: YOLO de pessoas nao carregado: %s" % e)
                print("[GDINO] Tentando GDINO para pessoas...")
                self._person_model_loaded = self._tile_model_loaded

    def detect_tiles(self, frame: np.ndarray) -> List[TileDetection]:
        """
        Detecta azulejos usando Grounding DINO com prompt de texto.
        Retorna mesma estrutura TileDetection do detector YOLO.
        """
        if not self._tile_model_loaded:
            return []

        detections = self._run_gdino(frame, GDINO_TILE_PROMPT,
                                     GDINO_BOX_THRESHOLD, GDINO_TEXT_THRESHOLD)

        # Converter para TileDetection
        tile_detections = []
        for box, score, label in detections:
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            w = x2 - x1
            h = y2 - y1

            # Criar poligono a partir do bbox (4 cantos)
            poly = np.array([
                [int(x1), int(y1)],
                [int(x2), int(y1)],
                [int(x2), int(y2)],
                [int(x1), int(y2)]
            ], dtype=np.int32)

            tile_detections.append(TileDetection(
                center_x=cx,
                center_y=cy,
                polygon=poly,
                confidence=score,
                width_px=w,
                height_px=h
            ))

        # Aplicar filtros de consistencia
        filtered = self._filter_detections(tile_detections)
        return filtered

    def detect_persons(self, frame: np.ndarray) -> List[PersonDetection]:
        """Detecta pessoas usando YOLO ou GDINO."""
        if not self._person_model_loaded:
            return []

        if self._person_model is not None:
            return self._detect_persons_yolo(frame)
        else:
            return self._detect_persons_gdino(frame)

    def _run_gdino(self, frame: np.ndarray, text_prompt: str,
                   box_threshold: float, text_threshold: float
                   ) -> List[Tuple[Tuple[float, float, float, float], float, str]]:
        """
        Executa Grounding DINO no frame.
        Retorna lista de (bbox, score, label).
        """
        from PIL import Image

        # Converter BGR (OpenCV) para RGB (PIL)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)

        # Processar inputs
        inputs = self._processor(
            images=image_pil,
            text=text_prompt,
            return_tensors="pt"
        ).to(self._device)

        # Inferencia sem gradientes
        with torch.no_grad():
            outputs = self._model(**inputs)

        # Post-processing
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image_pil.size[::-1]]  # (height, width)
        )

        detections = []
        if results and len(results) > 0:
            result = results[0]
            boxes = result["boxes"].cpu().numpy()
            scores = result["scores"].cpu().numpy()
            labels = result.get("labels", ["tile"] * len(boxes))

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes[i]
                detections.append((
                    (float(x1), float(y1), float(x2), float(y2)),
                    float(scores[i]),
                    labels[i] if isinstance(labels, list) else str(labels)
                ))

        return detections

    def _detect_persons_yolo(self, frame: np.ndarray) -> List[PersonDetection]:
        """Detecta pessoas com YOLO (mais rapido)."""
        results = self._person_model(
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

    def _detect_persons_gdino(self, frame: np.ndarray) -> List[PersonDetection]:
        """Detecta pessoas com Grounding DINO."""
        raw = self._run_gdino(frame, GDINO_PERSON_PROMPT, 0.4, 0.3)
        detections = []

        for box, score, label in raw:
            x1, y1, x2, y2 = box
            detections.append(PersonDetection(
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
                confidence=score
            ))

        return detections

    def _filter_detections(self, detections: List[TileDetection]) -> List[TileDetection]:
        """
        Filtra deteccoes para manter consistencia de tamanho.
        Mesmo filtro do detector YOLO.
        """
        if not detections:
            return detections

        filtered = []

        for det in detections:
            # Filtro aspect ratio
            if det.height_px > 0:
                ratio = det.width_px / det.height_px
                if ratio < config.TILE_ASPECT_RATIO_MIN or ratio > config.TILE_ASPECT_RATIO_MAX:
                    continue
            filtered.append(det)

        # Filtro de consistencia por mediana
        if len(filtered) >= 5:
            areas = [d.width_px * d.height_px for d in filtered]
            median_area = np.median(areas)

            if median_area > 0:
                min_area = median_area * (1.0 - config.TILE_SIZE_DEVIATION_MAX)
                max_area = median_area * (1.0 + config.TILE_SIZE_DEVIATION_MAX)
                filtered = [
                    d for d in filtered
                    if min_area <= (d.width_px * d.height_px) <= max_area
                ]

        # Filtro historico
        if self._avg_confirmed_area > 0 and len(filtered) > 0:
            min_area = self._avg_confirmed_area * (1.0 - config.TILE_SIZE_DEVIATION_MAX)
            max_area = self._avg_confirmed_area * (1.0 + config.TILE_SIZE_DEVIATION_MAX)
            filtered = [
                d for d in filtered
                if min_area <= (d.width_px * d.height_px) <= max_area
            ]

        return filtered

    def update_confirmed_tile_size(self, avg_width: float, avg_height: float):
        """Atualiza referencia de tamanho para filtros."""
        if avg_width > 0 and avg_height > 0:
            self._avg_confirmed_area = avg_width * avg_height

    def get_avg_tile_size_px(self, detections: List[TileDetection]) -> Optional[tuple]:
        """Calcula tamanho medio dos azulejos detectados."""
        if not detections:
            return None
        avg_w = np.mean([d.width_px for d in detections])
        avg_h = np.mean([d.height_px for d in detections])
        return (avg_w, avg_h)