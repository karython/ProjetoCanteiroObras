"""
Aplicacao principal - Servidor Flask e orquestrador do pipeline.
Coordena todos os modulos: deteccao, tracking, fileiras, pessoas, metricas.
"""

from flask import Flask, render_template, request, jsonify, Response
import cv2
import threading
import time
import config

# Escolher detector baseado na configuracao
if config.DETECTOR_TYPE == "gdino":
    from modules.detector_gdino import DetectorGDINO as DetectorClass
    from modules.detector_gdino import TileDetection, PersonDetection
else:
    from modules.detector import Detector as DetectorClass
    from modules.detector import TileDetection, PersonDetection

from modules.tile_tracker import TileTracker
from modules.row_analyzer import RowAnalyzer
from modules.person_tracker import PersonTracker
from modules.attribution import AttributionEngine
from modules.metrics import MetricsCalculator
from modules.annotator import FrameAnnotator

app = Flask(__name__)

# ==============================================================================
# ESTADO GLOBAL
# ==============================================================================
processing_active = False
current_frame = None
frame_lock = threading.Lock()
latest_metrics = {}
metrics_lock = threading.Lock()

# Instancias dos modulos
detector = DetectorClass()
tile_tracker = TileTracker()
row_analyzer = RowAnalyzer()
person_tracker = PersonTracker()
attribution_engine = AttributionEngine(person_tracker)
metrics_calc = MetricsCalculator()
annotator = FrameAnnotator()


def reset_all():
    """Reseta todos os modulos para nova sessao."""
    global latest_metrics
    tile_tracker.reset()
    row_analyzer.reset()
    person_tracker.reset()
    attribution_engine.reset()
    metrics_calc.reset()
    latest_metrics = {}


def process_video_thread(source: str):
    """
    Thread principal de processamento.
    Executa o pipeline completo frame a frame.
    """
    global processing_active, current_frame, latest_metrics

    print("=" * 70)
    print("  SISTEMA DE MONITORAMENTO DE AZULEJOS")
    print("  Modular | Fileiras | Trabalhadores | Vizinhanca")
    print("-" * 70)
    print("  Detector:               %s" % config.DETECTOR_TYPE.upper())
    if config.DETECTOR_TYPE == "yolo":
        print("  Confianca YOLO:         %.0f%%" % (config.YOLO_TILE_CONFIDENCE * 100))
    else:
        print("  Grounding DINO:         zero-shot")
    print("  Confirmacoes:           %dx" % config.CONFIRMACOES_NECESSARIAS)
    print("  Timeout candidato:      %.1fs" % config.TIMEOUT_CANDIDATO_SEGUNDOS)
    print("  Min azulejos/fileira:   %d" % config.MIN_TILES_PER_ROW)
    print("  Meta/hora:              %d azulejos" % config.META_AZULEJOS_POR_HORA)
    print("=" * 70)

    # Carregar modelos
    try:
        detector.load_models()
    except Exception as e:
        print("[ERRO] Falha ao carregar modelos: %s" % e)
        processing_active = False
        return

    # Abrir video
    video_source = source if source else 0
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("[ERRO] Nao foi possivel abrir video: %s" % video_source)
        processing_active = False
        return

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("[Video] Fonte: %s" % video_source)
    print("[Video] FPS: %.1f | Total frames: %d" % (video_fps, total_frames))
    print("-" * 70)

    frame_count = 0
    row_analysis_interval = max(1, int(video_fps * 2))
    cleanup_interval = max(1, int(video_fps * 2))
    log_interval = max(1, int(video_fps * 10))
    snapshot_interval = max(1, int(video_fps))

    # Cache de metricas para frames sem processamento YOLO
    cached_metrics = {}
    last_tile_detections_count = 0

    while processing_active and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[Video] Fim do video atingido.")
            break

        frame_count += 1
        elapsed_seconds = frame_count / video_fps

        # ==================================================================
        # Detector so roda a cada N frames para manter velocidade real
        # ==================================================================
        if config.DETECTOR_TYPE == "gdino":
            tile_interval = config.GDINO_TILE_EVERY_N_FRAMES
            person_interval = config.GDINO_PERSON_EVERY_N_FRAMES
        else:
            tile_interval = config.YOLO_TILE_EVERY_N_FRAMES
            person_interval = config.YOLO_PERSON_EVERY_N_FRAMES

        run_tile_detect = (frame_count % tile_interval == 0)
        run_person_detect = (frame_count % person_interval == 0)

        if run_tile_detect:
            # Atualizar referencia de tamanho no detector (para filtrar legendas)
            if tile_tracker.total_confirmed >= 10:
                detector.update_confirmed_tile_size(
                    tile_tracker.avg_tile_width_px,
                    tile_tracker.avg_tile_height_px
                )

            tile_detections = detector.detect_tiles(frame)
            last_tile_detections_count = len(tile_detections)

            newly_confirmed = tile_tracker.process_detections(
                tile_detections, elapsed_seconds
            )

            for tile in newly_confirmed:
                tile_tracker.classify_newly_placed(tile)

            if newly_confirmed:
                attribution_engine.attribute_tiles(newly_confirmed, elapsed_seconds)

        if run_person_detect:
            person_detections = detector.detect_persons(frame)
            person_tracker.update(person_detections, elapsed_seconds)

        # ==================================================================
        # Tarefas periodicas (leves, rodam sempre)
        # ==================================================================
        if frame_count % row_analysis_interval == 0:
            row_analyzer.analyze(
                tile_tracker.confirmed_tiles,
                tile_tracker.avg_tile_height_px,
                tile_tracker.avg_tile_width_px
            )

        if frame_count % cleanup_interval == 0:
            removed = tile_tracker.cleanup_expired_candidates(elapsed_seconds)
            if removed > 0:
                print("[Tracker] %d candidatos expirados removidos" % removed)

        if frame_count % snapshot_interval == 0:
            metrics_calc.record_snapshot(
                elapsed_seconds,
                tile_tracker.total_confirmed,
                tile_tracker.total_newly_placed
            )

        # Metricas: calcula a cada 0.5s, usa cache nos outros frames
        if frame_count % max(1, int(video_fps * 0.5)) == 0:
            cached_metrics = metrics_calc.calculate(
                tile_tracker=tile_tracker,
                row_analyzer=row_analyzer,
                person_tracker=person_tracker,
                elapsed_seconds=elapsed_seconds,
                detections_this_frame=last_tile_detections_count,
                frame_count=frame_count
            )

            with metrics_lock:
                latest_metrics = cached_metrics

        # ==================================================================
        # Anotar e exibir TODOS os frames (velocidade real)
        # ==================================================================
        annotated = annotator.annotate(
            frame, tile_tracker, row_analyzer, person_tracker, cached_metrics
        )

        with frame_lock:
            current_frame = annotated

        # Log periodico
        if frame_count % log_interval == 0:
            _print_status_log(cached_metrics, elapsed_seconds, frame_count)

    cap.release()
    processing_active = False

    # Log final
    print("\n" + "=" * 70)
    print("  PROCESSAMENTO FINALIZADO")
    print("-" * 70)
    with metrics_lock:
        _print_final_report(latest_metrics)
    print("=" * 70)


def _print_status_log(m: dict, elapsed: float, frame: int):
    """Imprime log de status no terminal."""
    print("\n--- %s | Frame %d ---" % (m.get('elapsed_time', ''), frame))
    print("  Confirmados: %d (Novos: %d | Pre-existentes: %d)" % (
        m.get('total_confirmed', 0),
        m.get('total_newly_placed', 0),
        m.get('total_pre_existing', 0)
    ))
    print("  Candidatos: %d | Deteccoes/frame: %d" % (
        m.get('total_candidates', 0),
        m.get('detections_this_frame', 0)
    ))
    print("  Fileiras: %d (%d completas)" % (
        m.get('total_rows', 0),
        m.get('complete_rows', 0)
    ))
    print("  Velocidade: %.1f az/h (media: %.1f az/h)" % (
        m.get('current_per_hour', 0),
        m.get('avg_per_hour', 0)
    ))
    print("  Trabalhadores ativos: %d" % m.get('active_workers', 0))


def _print_final_report(m: dict):
    """Imprime relatorio final."""
    print("  Total confirmados:    %d" % m.get('total_confirmed', 0))
    print("  Recem-colocados:      %d" % m.get('total_newly_placed', 0))
    print("  Pre-existentes:       %d" % m.get('total_pre_existing', 0))
    print("  Area total:           %.2f m2" % m.get('area_total_m2', 0))
    print("  Fileiras completas:   %d / %d" % (
        m.get('complete_rows', 0), m.get('total_rows', 0)
    ))
    print("  Velocidade media:     %.1f az/h" % m.get('avg_per_hour', 0))
    print("  Tempo total:          %s" % m.get('elapsed_time', ''))

    rows = m.get('rows_summary', [])
    if rows:
        print("\n  Detalhes por fileira:")
        for r in rows:
            status = "COMPLETA" if r['is_complete'] else "parcial"
            print("    F%d: %d azulejos | %.1fs | %.2f az/min | %s" % (
                r['row_id'] + 1, r['tile_count'],
                r['duration_seconds'], r['tiles_per_minute'], status
            ))

    workers = m.get('workers_summary', [])
    if workers:
        print("\n  Producao por trabalhador:")
        for w in workers:
            print("    %s: %d azulejos | %.1f az/h | %d fileiras" % (
                w['worker_id'], w['tiles_attributed'],
                w['tiles_per_hour'], w['rows_participated']
            ))


# ==============================================================================
# ROTAS FLASK
# ==============================================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/start_processing', methods=['POST'])
def start():
    global processing_active
    data = request.json or {}
    source = data.get('video_source', config.DEFAULT_VIDEO_SOURCE)

    reset_all()
    processing_active = True

    thread = threading.Thread(target=process_video_thread, args=(source,), daemon=True)
    thread.start()

    return jsonify({'status': 'started', 'source': source})


@app.route('/stop_processing', methods=['POST'])
def stop():
    global processing_active
    processing_active = False
    return jsonify({'status': 'stopped'})


@app.route('/get_metrics')
def get_metrics_route():
    with metrics_lock:
        return jsonify(latest_metrics)


@app.route('/video_feed')
def video_feed():
    def gen():
        while True:
            with frame_lock:
                if current_frame is None:
                    time.sleep(0.1)
                    continue
                frame = current_frame.copy()

            ret, buf = cv2.imencode('.jpg', frame,
                                     [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' +
                       buf.tobytes() + b'\r\n')

    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("  SERVIDOR DE MONITORAMENTO DE AZULEJOS")
    print("  Acesse: http://localhost:%d" % config.SERVER_PORT)
    print("=" * 70 + "\n")

    app.run(
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        debug=True
    )