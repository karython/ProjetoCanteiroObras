"""
Configuracoes centralizadas do sistema de monitoramento.
Altere os valores aqui para ajustar o comportamento de todo o sistema.
"""

# ==============================================================================
# MODELO YOLO - AZULEJOS
# ==============================================================================
YOLO_TILE_MODEL_PATH = 'best.pt'
YOLO_TILE_CONFIDENCE = 0.85

# ==============================================================================
# FILTROS DE DETECCAO
# Azulejos reais tem tamanho consistente. Legendas/marcacoes de referencia
# sao menores ou tem proporcoes diferentes.
# ==============================================================================
# Area minima em pixels^2 para aceitar uma deteccao como azulejo.
# Ajuste com base na resolucao do video e distancia da camera.
# 0 = desativado (calcula automaticamente apos primeiras deteccoes).
TILE_MIN_AREA_PX = 0

# Ratio min/max entre largura e altura do OBB.
# Azulejo real e aproximadamente quadrado (ratio proximo de 1.0).
# Marcacoes podem ser retangulares.
TILE_ASPECT_RATIO_MIN = 0.5
TILE_ASPECT_RATIO_MAX = 2.0

# Fator de desvio permitido em relacao ao tamanho medio.
# Ex: 0.5 = aceita deteccoes entre 50% e 150% do tamanho medio.
# So ativa apos ter pelo menos 10 azulejos confirmados para ter media confiavel.
TILE_SIZE_DEVIATION_MAX = 0.5

# ==============================================================================
# MODELO YOLO - PESSOAS
# Usa modelo pre-treinado COCO para detectar pessoas (classe 0).
# Se voce treinou seu proprio modelo com classe "pessoa", altere o path.
# ==============================================================================
YOLO_PERSON_MODEL_PATH = 'yolov8n.pt'  # Modelo padrao COCO
YOLO_PERSON_CONFIDENCE = 0.50
PERSON_CLASS_ID = 0  # Classe "person" no COCO

# ==============================================================================
# DIMENSOES REAIS DOS AZULEJOS (metros)
# ==============================================================================
TILE_REAL_WIDTH_M = 0.30
TILE_REAL_HEIGHT_M = 0.30
TILE_REAL_AREA_M2 = TILE_REAL_WIDTH_M * TILE_REAL_HEIGHT_M

# ==============================================================================
# ESTIMATIVAS DO PROJETO
# ==============================================================================
TOTAL_ESTIMADO_AZULEJOS = 130
META_AZULEJOS_POR_HORA = 20

# ==============================================================================
# TRACKING ESPACIAL
# ==============================================================================
# Fracao da dimensao media do azulejo usada como threshold de proximidade.
# Ex: 0.5 = metade do tamanho medio do azulejo detectado.
# Se nao houver deteccoes ainda, usa DISTANCIA_FALLBACK_PIXELS.
DISTANCIA_FRACAO_TILE = 0.35
DISTANCIA_FALLBACK_PIXELS = 40

# Periodo de aquecimento (segundos).
# Todos os azulejos confirmados durante este periodo sao considerados
# PRE-EXISTENTES (ja estavam na parede quando a camera ligou).
# Somente azulejos confirmados APOS o aquecimento podem ser "recem-colocados".
WARMUP_SECONDS = 15.0

# Sistema de confirmacao acumulativa
CONFIRMACOES_NECESSARIAS = 3
TIMEOUT_CANDIDATO_SEGUNDOS = 5.0

# ==============================================================================
# ANALISE DE FILEIRAS
# ==============================================================================
# Fracao da altura do azulejo para agrupar em mesma fileira (tolerancia Y).
# REDUZIDO: 0.25 = azulejos com diferenca Y menor que 25% da altura sao mesma fileira.
# Valor anterior (0.4) estava misturando fileiras adjacentes.
ROW_GROUPING_Y_TOLERANCE = 0.25

# Fracao da largura do azulejo para considerar "vizinho lateral".
# 1.5 = centros precisam estar a no maximo 1.5x a largura do azulejo.
NEIGHBOR_X_TOLERANCE = 1.5

# Fracao da altura do azulejo para considerar "vizinho vertical".
NEIGHBOR_Y_TOLERANCE = 1.5

# Numero minimo de azulejos alinhados para considerar que formam uma fileira.
MIN_TILES_PER_ROW = 3

# ==============================================================================
# DETECCAO DE LIMITES DA PAREDE
# ==============================================================================
# Quando N fileiras tem azulejos com X semelhante nas bordas, considera limite da parede.
MIN_ROWS_FOR_WALL_EDGE = 2
WALL_EDGE_X_TOLERANCE_FRACTION = 0.3  # Fracao da largura do tile

# ==============================================================================
# ATRIBUICAO AZULEJO -> TRABALHADOR
# ==============================================================================
# Distancia maxima em pixels entre pessoa e azulejo para atribuicao.
# Se nenhuma pessoa estiver dentro desse raio, o azulejo fica "sem atribuicao".
MAX_ATTRIBUTION_DISTANCE_PIXELS = 300

# ==============================================================================
# METRICAS
# ==============================================================================
JANELA_VELOCIDADE_SEGUNDOS = 300  # 5 minutos para velocidade atual
HISTORICO_MAX_REGISTROS = 7200

# ==============================================================================
# VIDEO / STREAMING
# ==============================================================================
JPEG_QUALITY = 85
DEFAULT_VIDEO_SOURCE = 'cenaGravadaCompleta.mp4'

# Tipo de detector: "yolo" ou "gdino"
# "yolo"  = Modelo YOLO OBB treinado (rapido, precisa de modelo treinado)
# "gdino" = Grounding DINO zero-shot (mais preciso, sem modelo treinado, mais lento)
DETECTOR_TYPE = "gdino"

# Processamento de frames:
# Detector roda a cada N frames para manter velocidade em tempo real.
# Frames intermediarios exibem as anotacoes anteriores sem rodar deteccao.
YOLO_TILE_EVERY_N_FRAMES = 3    # Detecta azulejos a cada 3 frames (YOLO)
YOLO_PERSON_EVERY_N_FRAMES = 10  # Detecta pessoas a cada 10 frames

# GDINO e mais lento, roda menos frequentemente
GDINO_TILE_EVERY_N_FRAMES = 8   # Detecta azulejos a cada 8 frames (GDINO)
GDINO_PERSON_EVERY_N_FRAMES = 15 # Pessoas a cada 15 frames

# ==============================================================================
# CORES PARA ANOTACAO (BGR para OpenCV)
# ==============================================================================
COLOR_TILE_CONFIRMED = (0, 0, 200)      # Vermelho escuro
COLOR_TILE_CANDIDATE = (0, 140, 255)    # Laranja
COLOR_TILE_NEW = (0, 220, 0)            # Verde - recem colocado
COLOR_ROW_COMPLETE = (200, 200, 0)      # Ciano - fileira completa
COLOR_PERSON_BOX = (200, 150, 0)        # Azul
COLOR_ATTRIBUTION_LINE = (0, 200, 200)  # Amarelo
COLOR_WALL_EDGE = (180, 180, 180)       # Cinza
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_BG = (0, 0, 0)

# ==============================================================================
# SERVIDOR
# ==============================================================================
SERVER_HOST = '0.0.0.0'
SERVER_PORT = 5000