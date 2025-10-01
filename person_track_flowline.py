import cv2
import torch
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from PIL import Image
from torchvision import models, transforms
from collections import deque
import glob
import os


VIDEO_PATH = "Task_Video.mp4"
REF_FOLDER = "ref_images"
OUT_BBOX = "Task_Output_bbox.mp4"
OUT_FLOW = "Task_Output_flow.mp4"
MAX_TRAJECTORY = 500
SIM_THRESHOLD = 0.6
print("[INFO] Loading YOLOv5...")
yolo = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
yolo.eval()


tracker = DeepSort(max_age=30)

resnet = models.resnet50(pretrained=True)
resnet.fc = torch.nn.Identity()
resnet.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def get_embedding(pil_img):
    tensor = transform(pil_img).unsqueeze(0)
    with torch.no_grad():
        emb = resnet(tensor).numpy().flatten()
    return emb / (np.linalg.norm(emb) + 1e-8)

def cosine_sim(a, b):
    return np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b)+1e-8)

print(f"[INFO] Loading reference images from {REF_FOLDER} ...")
ref_embeddings = []
for img_path in glob.glob(os.path.join(REF_FOLDER, "*")):
    try:
        img = Image.open(img_path).convert("RGB")
        emb = get_embedding(img)
        ref_embeddings.append(emb)
        print(f"   Loaded reference: {img_path}")
    except Exception as e:
        print(f"   [WARN] Failed to load {img_path}: {e}")

if len(ref_embeddings) == 0:
    raise RuntimeError("No reference images found in ref_images folder!")

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer_bbox = cv2.VideoWriter(OUT_BBOX, fourcc, fps, (W,H))
writer_flow = cv2.VideoWriter(OUT_FLOW, fourcc, fps, (W,H))

print(f"[INFO] Video opened: {VIDEO_PATH} | FPS={fps:.2f} | Size={W}x{H}")

target_track_id = None
trajectory = deque(maxlen=MAX_TRAJECTORY)
first_timestamp = None
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1

    
    results = yolo(frame)
    dets = results.xyxy[0].cpu().numpy()
    detections_for_tracker = []

    for x1,y1,x2,y2,conf,cls in dets:
        if int(cls) == 0 and conf > 0.3:  # class=person
            bbox = [int(x1), int(y1), int(x2-x1), int(y2-y1)]
            detections_for_tracker.append((bbox, conf, "person"))

    
    tracks = tracker.update_tracks(detections_for_tracker, frame=frame)

    for t in tracks:
        if not t.is_confirmed() or t.time_since_update > 0:
            continue
        track_id = t.track_id
        l,t_,r,b = t.to_ltrb()
        x1,y1,x2,y2 = map(int, [l,t_,r,b])

        
        if target_track_id is None:
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                emb = get_embedding(crop_pil)
                sims = [cosine_sim(emb, ref) for ref in ref_embeddings]
                best_sim = max(sims)
                if best_sim > SIM_THRESHOLD:
                    target_track_id = track_id
                    first_timestamp = frame_idx / fps
                    print(f"[INFO] Target locked: track_id={track_id}, frame={frame_idx}, sim={best_sim:.2f}")

        
        if track_id == target_track_id:
            cx, cy = (x1+x2)//2, (y1+y2)//2
            trajectory.append((cx,cy))
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"Target {track_id}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    
    writer_bbox.write(frame)

    flow_frame = frame.copy()
    if len(trajectory) >= 2:
        pts = np.array(trajectory, dtype=np.int32)
        cv2.polylines(flow_frame, [pts], isClosed=False, color=(0,0,255), thickness=3)
    writer_flow.write(flow_frame)

    cv2.imshow("Tracking", flow_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
writer_bbox.release()
writer_flow.release()
cv2.destroyAllWindows()

if first_timestamp:
    print(f"[RESULT] Target first appears at {first_timestamp:.2f} sec")
else:
    print("[RESULT] Target not found")
print("[INFO] Outputs:", OUT_BBOX, OUT_FLOW)
