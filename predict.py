#!/usr/bin/env python3
# predict.py

import argparse
import time
import os
from ultralytics import YOLO

def parse_args():
    p = argparse.ArgumentParser(description="YOLOv11 推理（含保存置信度 + FPS统计）")
    p.add_argument('--model',   type=str,
                   default=r'D:\fyc_code\YOLO\v11\ultralytics-main\runs\detect\fire_v11\weights\best.pt',
                   help='检测模型权重或 .yaml 配置')
    # runs/fire_final/data1/data1_ESAF_up/ESAF_up_data1_7/weights/best.pt
    # runs/fire_final/data1/data1_ESAF/ESAF_data1_10/weights/best.pt
    p.add_argument('--source',  type=str,
                   default=r'F:\date_uav_fire\fire_dataset\fire_smoke_backup\0101001210100000000_1_fixed_2025-03-13_14-28-11',
                   help='输入：图片/文件夹/视频/摄像头(0)')
    p.add_argument('--project', type=str, default=r'D:\data\yolo11\fire\UAV\3\Predict',
                   help='输出项目根目录 (project)')
    p.add_argument('--save', type=bool, default=True,
                   help='是否存储可视化结果')
    p.add_argument('--name',    type=str, default='4',
                   help='本次运行名称 (name)')
    p.add_argument('--save_txt', type=bool, default=True,
                   help='是否保存预测框到 txt 文件')
    p.add_argument('--save_conf', type=bool, default=False,
                   help='是否在 txt 中保存置信度')
    return p.parse_args()

def main():
    args = parse_args()
    model = YOLO(args.model)

    results = model.predict(
        source=args.source,
        project=args.project,
        save=args.save,
        name=args.name,
        stream=True,
        visualize=False,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
    )

    # === FPS 统计 ===
    frame_count = 0
    start_time = time.time()

    for _ in results:
        frame_count += 1

    elapsed = time.time() - start_time
    fps = frame_count / elapsed if elapsed > 0 else 0

    # 打印 FPS
    print(f"FPS: {fps:.2f}")

    # === 自动生成 fps_out 文件路径 ===
    safe_name = args.name.replace("/", "_")
    fps_out = os.path.join(args.project, f"{safe_name}.txt")

    # 保存 FPS 到文件
    os.makedirs(args.project, exist_ok=True)
    with open(fps_out, "w", encoding="utf-8") as f:
        f.write(f"FPS: {fps:.2f}\n")

if __name__ == '__main__':
    main()