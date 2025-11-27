import argparse
import os
import time
import json
import datetime
import sys

import cv2
import torch
import torch.utils.model_zoo as model_zoo

from nanodet.data.batch_process import stack_batch_img
from nanodet.data.collate import naive_collate
from nanodet.data.transform import Pipeline
from nanodet.model.arch import build_model
from nanodet.util import Logger, cfg, load_config, load_model_weight



# Redirección ultra-temprana
if sys.stdout is None or not hasattr(sys.stdout, 'write'):
    sys.stdout = open('stdout.log', 'w')
if sys.stderr is None or not hasattr(sys.stderr, 'write'):
    sys.stderr = open('stderr.log', 'w')

# Configurar PyTorch antes de cualquier import
#os.environ['TORCH_HUB'] = './torch_hub'
#os.environ['TORCH_HOME'] = './torch_home'
#os.environ["TORCH_HUB_DISABLE"] = "1"
#os.environ["HOME"] = os.getcwd()

# Crear directorios necesarios
#os.makedirs('./torch_hub', exist_ok=True)
#os.makedirs('./torch_home', exist_ok=True)

#torch.hub._validate_not_a_forked_repo = lambda *args, **kwargs: True
#torch.hub._get_cache_or_reload = lambda *args, **kwargs: None
torch.hub.load_state_dict_from_url = lambda *args, **kwargs: torch.load(
    "models/shufflenetv2_x1-5666bf0f80.pth", map_location="cpu"
)


model_zoo.load_url = lambda *args, **kwargs: torch.load(
    "models/shufflenetv2_x1-5666bf0f80.pth", map_location="cpu"
)
# -------------------------------- ROI / IoU --------------------------------
def compute_iou(bbox1, bbox2):
    x11, y11, x12, y12, _ = bbox1
    x21, y21, x22, y22, _ = bbox2

    inter_x1 = max(x11, x21)
    inter_y1 = max(y11, y21)
    inter_x2 = min(x12, x22)
    inter_y2 = min(y12, y22)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area <= 0:
        return 0.0

    area1 = max(0.0, (x12 - x11)) * max(0.0, (y12 - y11))
    area2 = max(0.0, (x22 - x21)) * max(0.0, (y22 - y21))
    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0

    return inter_area / union


# ----------------------------- Centroide alto ------------------------------
def compute_body_centroid(bbox, alpha=0.35):
    """
    Centroide subido hacia cuello/pecho.
    alpha = 0 -> top, 1 -> bottom
    """
    x1, y1, x2, y2, _ = bbox
    cx = (x1 + x2) / 2.0
    cy = y1 + alpha * (y2 - y1)
    return cx, cy


class Track:
    def __init__(self, track_id, centroid, bbox, frame_index, line_y):
        self.id = track_id
        self.centroid = centroid  # (cx, cy)
        self.bbox = bbox          # (x1, y1, x2, y2, score)
        self.last_frame = frame_index
        self.counted = False
        self.last_cross_dir = None  # "in" o "out"
        self.last_y = centroid[1]
        self.last_region = "up" if centroid[1] < line_y else "down"


class Predictor(object):
    def __init__(self, cfg, model_path, logger, device="cpu"):
        self.cfg = cfg
        self.device = device

        model = build_model(cfg.model)
        ckpt = torch.load(model_path, map_location=lambda storage, loc: storage)
        load_model_weight(model, ckpt, logger)

        if cfg.model.arch.backbone.name == "RepVGG":
            deploy_config = cfg.model
            deploy_config.arch.backbone.update({"deploy": True})
            deploy_model = build_model(deploy_config)
            from nanodet.model.backbone.repvgg import repvgg_det_model_convert
            model = repvgg_det_model_convert(model, deploy_model)

        self.model = model.to(device).eval()
        self.pipeline = Pipeline(cfg.data.val.pipeline, cfg.data.val.keep_ratio)

        # índice de clase para "person"
        if hasattr(cfg, "class_names") and "person" in cfg.class_names:
            self.person_class_id = cfg.class_names.index("person")
        else:
            self.person_class_id = 0  # fallback

    def inference(self, img):
        img_info = {"id": 0}
        if isinstance(img, str):
            img_info["file_name"] = os.path.basename(img)
            img = cv2.imread(img)
        else:
            img_info["file_name"] = None

        height, width = img.shape[:2]
        img_info["height"] = height
        img_info["width"] = width
        meta = dict(img_info=img_info, raw_img=img, img=img)
        meta = self.pipeline(None, meta, self.cfg.data.val.input_size)
        meta["img"] = torch.from_numpy(meta["img"].transpose(2, 0, 1)).to(self.device)
        meta = naive_collate([meta])
        meta["img"] = stack_batch_img(meta["img"], divisible=32)

        with torch.no_grad():
            det_results = self.model.inference(meta)
        return meta, det_results

    def get_person_detections(self, det_results, img_id=0, score_thresh=0.60):
        """
        det_results: dict[img_id] -> dict[class_id] -> list[[x1,y1,x2,y2,score], ...]
        o dict[img_id] -> (bboxes, labels)
        Devuelve lista de (x1,y1,x2,y2,score) sólo para personas.
        """
        if isinstance(det_results, dict):
            if img_id in det_results:
                dets_img = det_results[img_id]
            elif len(det_results) > 0:
                first_key = list(det_results.keys())[0]
                dets_img = det_results[first_key]
            else:
                return []
        else:
            dets_img = det_results

        person_dets = []

        # Formato: dict por clase
        if isinstance(dets_img, dict):
            raw_list = dets_img.get(self.person_class_id, [])
            for det in raw_list:
                if isinstance(det, (list, tuple)):
                    if len(det) >= 5:
                        x1, y1, x2, y2, score = det[:5]
                    elif len(det) == 4:
                        x1, y1, x2, y2 = det
                        score = 1.0
                    else:
                        continue
                    if score >= score_thresh:
                        person_dets.append(
                            (float(x1), float(y1), float(x2), float(y2), float(score))
                        )

        # Formato: (bboxes, labels)
        elif isinstance(dets_img, (list, tuple)) and len(dets_img) == 2:
            det_bboxes, det_labels = dets_img
            for bbox, label in zip(det_bboxes, det_labels):
                try:
                    lbl = int(label)
                except Exception:
                    continue
                if lbl != self.person_class_id:
                    continue
                if hasattr(bbox, "tolist"):
                    bbox = bbox.tolist()
                if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
                    continue
                x1, y1, x2, y2 = bbox[:4]
                score = bbox[4] if len(bbox) > 4 else 1.0
                if score >= score_thresh:
                    person_dets.append(
                        (float(x1), float(y1), float(x2), float(y2), float(score))
                    )

        return person_dets


def log_event(json_path, input_src, direction, total_in, total_out, track_id, frame_idx):
    """Escribe un evento JSONL."""
    if not json_path:
        return

    total_persons = int(total_in + total_out)

    event = {
        "Input": str(input_src),
        "timestamp": datetime.datetime.now().isoformat(),
        "direction": str(direction),  # "in" / "out"
        "total_in": int(total_in),
        "total_out": int(total_out),
        "track_id": int(track_id),
        "Total_Persons": total_persons,
        "frame_index": int(frame_idx),
    }

    try:
        with open(json_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[WARN] No se pudo escribir en el log JSON: {e}")


def parse_args():
    parser = argparse.ArgumentParser("NanoDet People Counter (IoU + centroide alto)")
    parser.add_argument("--config", required=True, help="model config file path")
    parser.add_argument("--model", required=True, help="model file path")
    parser.add_argument(
        "--source",
        default="0",
        help="Ruta de video / RTSP o índice de cámara (para webcam)",
    )
    parser.add_argument(
        "--source_type",
        choices=["video", "webcam", "rtsp"],
        default="webcam",
        help="Tipo de fuente de video",
    )
    parser.add_argument(
        "--line",
        nargs=4,
        type=int,
        metavar=("x1", "y1", "x2", "y2"),
        default=[100, 400, 1200, 400],
        help="Coordenadas de la línea de conteo",
    )
    parser.add_argument(
        "--frame_stride",
        type=int,
        default=1,
        help="Procesar 1 de cada N frames para el detector",
    )
    parser.add_argument(
        "--conf_thres",
        type=float,
        default=0.60,
        help="Umbral de confianza para personas",
    )
    parser.add_argument(
        "--max_age",
        type=int,
        default=30,
        help="Frames que puede estar un track sin verse antes de eliminarlo",
    )
    parser.add_argument(
        "--iou_thresh",
        type=float,
        default=0.3,
        help="IoU mínimo para asociar detecciones a tracks",
    )
    parser.add_argument(
        "--line_rel",
        nargs=4,
        type=float,
        metavar=("x1r", "yr1", "x2r", "yr2"),
        help="Coordenadas normalizadas 0-1 de la linea (x1r y1r x2r y2r)",
    )
    parser.add_argument(
        "--json_log",
        type=str,
        default=None,
        help="Ruta de archivo JSONL para log de eventos IN/OUT en tiempo real",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    load_config(cfg, args.config)
    logger = Logger(-1, use_tensorboard=False)

    # Preparamos carpeta de log si aplica
    if args.json_log:
        log_dir = os.path.dirname(args.json_log)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Usando dispositivo: {device}")

    predictor = Predictor(cfg, args.model, logger, device=device)

    # Fuente de video
    if args.source_type == "webcam":
        cap = cv2.VideoCapture(int(args.source))
        input_src = int(args.source)
    else:
        cap = cv2.VideoCapture(args.source)
        input_src = args.source

    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la fuente de video: {args.source}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Resolucion video: {width}x{height}")

    # Línea absoluta o relativa
    if args.line_rel is not None:
        rx1, ry1, rx2, ry2 = args.line_rel
        x1 = int(rx1 * width)
        y1 = int(ry1 * height)
        x2 = int(rx2 * width)
        y2 = int(ry2 * height)
    else:
        x1, y1, x2, y2 = args.line

    line_y = 0.5 * (y1 + y2)  # asumimos línea horizontal o casi

    total_in = 0
    total_out = 0
    tracks = {}
    next_track_id = 0
    frame_idx = 0
    prev_time = time.time()

    logger.log('Presiona "Esc", "q" o "Q" para salir.')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Dibujar la línea
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

        run_det = (frame_idx % args.frame_stride == 0)

        if run_det:
            meta, det_results = predictor.inference(frame)
            detections = predictor.get_person_detections(
                det_results, img_id=0, score_thresh=args.conf_thres
            )

            if len(detections) == 0:
                # No hubo detecciones, sólo envejecemos tracks
                for tid in list(tracks.keys()):
                    if frame_idx - tracks[tid].last_frame > args.max_age:
                        del tracks[tid]
            else:
                if len(tracks) == 0:
                    # No había tracks, creamos uno por detección
                    for det_bbox in detections:
                        cx, cy = compute_body_centroid(det_bbox)
                        tracks[next_track_id] = Track(
                            next_track_id, (cx, cy), det_bbox, frame_idx, line_y
                        )
                        next_track_id += 1
                else:
                    # Matching IoU
                    track_ids = list(tracks.keys())
                    unmatched_tracks = set(track_ids)
                    unmatched_dets = set(range(len(detections)))
                    matches = []

                    iou_candidates = []
                    for tid in track_ids:
                        tb = tracks[tid].bbox
                        for di, det_bbox in enumerate(detections):
                            iou = compute_iou(tb, det_bbox)
                            if iou > 0.0:
                                iou_candidates.append((iou, tid, di))

                    # ordenar por IoU descendente
                    iou_candidates.sort(key=lambda x: x[0], reverse=True)

                    for iou, tid, di in iou_candidates:
                        if iou < args.iou_thresh:
                            break
                        if tid not in unmatched_tracks or di not in unmatched_dets:
                            continue
                        matches.append((tid, di))
                        unmatched_tracks.remove(tid)
                        unmatched_dets.remove(di)

                    # Actualizar tracks emparejados
                    for tid, di in matches:
                        det_bbox = detections[di]
                        cx, cy = compute_body_centroid(det_bbox)
                        new_region = "up" if cy < line_y else "down"
                        trk = tracks[tid]

                        if not trk.counted:
                            # --------- LÓGICA CORREGIDA ----------
                            if trk.last_region == "up" and new_region == "down":
                                # arriba -> abajo => IN
                                total_in += 1
                                trk.counted = True
                                trk.last_cross_dir = "in"
                                log_event(
                                    args.json_log,
                                    input_src,
                                    "in",
                                    total_in,
                                    total_out,
                                    tid,
                                    frame_idx,
                                )
                            elif trk.last_region == "down" and new_region == "up":
                                # abajo -> arriba => OUT
                                total_out += 1
                                trk.counted = True
                                trk.last_cross_dir = "out"
                                log_event(
                                    args.json_log,
                                    input_src,
                                    "out",
                                    total_in,
                                    total_out,
                                    tid,
                                    frame_idx,
                                )

                        trk.centroid = (cx, cy)
                        trk.bbox = det_bbox
                        trk.last_frame = frame_idx
                        trk.last_y = cy
                        trk.last_region = new_region

                    # Crear nuevos tracks para detecciones no asociadas
                    for di in unmatched_dets:
                        det_bbox = detections[di]
                        cx, cy = compute_body_centroid(det_bbox)
                        tracks[next_track_id] = Track(
                            next_track_id, (cx, cy), det_bbox, frame_idx, line_y
                        )
                        next_track_id += 1

                    # Envejecer/eliminar tracks no emparejados
                    for tid in list(tracks.keys()):
                        if tid not in [m[0] for m in matches]:
                            if frame_idx - tracks[tid].last_frame > args.max_age:
                                del tracks[tid]

        # Dibujar tracks actuales
        for tid, trk in tracks.items():
            x1b, y1b, x2b, y2b, score = trk.bbox
            color = (0, 255, 0) if trk.counted else (255, 0, 0)

            cv2.rectangle(
                frame,
                (int(x1b), int(y1b)),
                (int(x2b), int(y2b)),
                color,
                2,
            )
            # Centroide “alto”
            cx, cy = trk.centroid
            cv2.circle(frame, (int(cx), int(cy)), 4, (0, 255, 255), -1)

            label = f"ID {tid}"
            cv2.putText(
                frame,
                label,
                (int(x1b), int(y1b) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        # FPS
        now = time.time()
        #fps = 1.0 / (now - prev_time)
        #prev_time = now
        elapsed = now - prev_time
        if elapsed > 0:
            fps = 1.0 / elapsed
        else:
            fps = 0
        prev_time = now

        total_persons = total_in + total_out

        # Contadores en pantalla (CORREGIDOS)
        cv2.putText(
            frame,
            f"IN  : {total_in}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"OUT : {total_out}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"TOTAL: {total_persons}",
            (10, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"FPS : {fps:.1f}",
            (10, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("NanoDet People Counter (IoU)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q") or key == ord("Q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[RESUMEN] Total IN: {total_in} | Total OUT: {total_out} | TOTAL: {total_in + total_out}")

if __name__ == "__main__":
    main()
