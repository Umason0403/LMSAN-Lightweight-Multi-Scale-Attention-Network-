import cv2
import torch
from ultralytics import YOLO
from bytetrack.yolox.tracker.byte_tracker import BYTETracker
from types import SimpleNamespace

# 1. 初始化
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = YOLO('fire2_yolo11s.yaml').to(device).eval()

# 构造一个“类 argparse.Namespace”的参数对象
args = SimpleNamespace(
    track_thresh=0.3,   # 低分检测阈值
    match_thresh=0.8,   # 匹配阈值
    track_buffer=30,    # 缓冲帧数
    max_time_lost=30    # 可选：最长丢失帧数（ByteTrack 默认用这个字段）
)

tracker = BYTETracker(args, frame_rate=30)

# 2. 视频循环
cap = cv2.VideoCapture('video.mp4')
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. 直接调用底层 forward 拿到 bboxes+embeddings
    img = model.model.preprocess(frame)
    with torch.no_grad():
        dets = model.model(img)

    # dets[0] 包含 .boxes 和 .embeddings
    boxes   = dets[0].boxes.xyxy.cpu().numpy()       # [N,4]
    scores  = dets[0].boxes.conf.cpu().numpy()       # [N]
    cls_ids = dets[0].boxes.cls.cpu().numpy().astype(int)  # [N]
    embs    = dets[0].embeddings.cpu().numpy()       # [N, feat_dim]

    # 4. 更新跟踪
    tlwhs = [[x1, y1, x2-x1, y2-y1] for x1, y1, x2, y2 in boxes]
    online_targets = tracker.update(tlwhs, scores.tolist(), cls_ids.tolist(), embs, frame)

    # 5. 可视化
    for t in online_targets:
        x, y, w, h = map(int, t.tlwh)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"ID:{t.track_id}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow('Track', frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
