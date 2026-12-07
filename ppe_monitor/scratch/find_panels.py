import cv2
from pathlib import Path
from ultralytics import YOLO
import sys

BASE_DIR = Path('d:/edu/finalyr/praneetha/ppe_monitor')
sys.path.insert(0, str(BASE_DIR))

from utils.video_source import VideoSource
from utils.hungarian_assoc import associate_hungarian

def get_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-5)
    return iou

videos = [
    "10810476-hd_1920_1080_30fps.mp4",
    "13751987-uhd_3840_2160_50fps.mp4",
    "19832492-hd_1920_1080_25fps.mp4",
    "7668157-hd_1080_1920_25fps.mp4",
    "8964731-uhd_3840_2160_25fps.mp4",
    "8965542-uhd_2160_3840_25fps.mp4"
]

model = YOLO(str(BASE_DIR / 'runs' / 'detect' / 'ppe_training' / 'weights' / 'best.pt'))

success_found = False
failure_found = False
success_frame_saved = False

for vname in videos:
    vpath = BASE_DIR / 'data' / 'videos' / vname
    if not vpath.exists(): continue
    
    print(f"Scanning {vname}...")
    with VideoSource(str(vpath), target_fps=15, imgsz=640) as vs:
        for idx, (frame, vid_ts) in enumerate(vs):
            if idx > 1500: break
            
            results = model.track(frame, conf=0.30, iou=0.45, device='cuda', tracker='bytetrack.yaml', persist=True, verbose=False)
            if not results or results[0].boxes is None: continue
            
            person_boxes = []
            ppe_dets = []
            for b in results[0].boxes:
                cname = model.names[int(b.cls.item())].lower()
                xyxy = b.xyxy[0].tolist()
                if cname == 'person' and b.id is not None:
                    person_boxes.append({'box': xyxy, 'conf': float(b.conf.item()), 'track_id': int(b.id.item())})
                elif cname in ['helmet', 'vest', 'goggles', 'no-helmet']:
                    ppe_dets.append({'box': xyxy, 'conf': float(b.conf.item()), 'ppe_key': cname.replace('-', '_')})
                    
            workers = associate_hungarian(person_boxes, ppe_dets)
            
            # Success heuristic: 4+ workers, all have helmets assigned correctly (not missing)
            if not success_frame_saved and len(workers) >= 4 and all(w.get('helmet') for w in workers):
                print(f"SUCCESS PANEL: Found in {vname} at frame {idx}, ts {vid_ts:.2f}s")
                cv2.imwrite(str(BASE_DIR / 'results' / 'panel_success.png'), results[0].plot())
                success_found = True
                
            # Failure heuristic: Two workers heavily overlapping (IoU > 0.5) causing assignment confusion
            if not failure_found and len(workers) >= 2:
                for i in range(len(workers)):
                    for j in range(i+1, len(workers)):
                        if get_iou(workers[i]['box'], workers[j]['box']) > 0.5:
                            print(f"FAILURE PANEL: Found high overlap confusion in {vname} at frame {idx}, ts {vid_ts:.2f}s")
                            cv2.imwrite(str(BASE_DIR / 'results' / 'panel_failure_cases.png'), results[0].plot())
                            failure_found = True
                            break
                    if failure_found: break

            if success_found and failure_found:
                break
    if success_found and failure_found:
        break

if not success_found:
    print("No genuine success frame found matching heuristic.")
if not failure_found:
    print("No genuine failure frame found matching heuristic.")
