from ultralytics import YOLO
import argparse
def parse_args():
    parser = argparse.ArgumentParser(description="Train LMSAN on custom dataset")
    parser.add_argument('--model', type=str, default='fire_cfg/LMSAN.yaml')
    parser.add_argument('--data', type=str, default='dataset/data.yaml')
    parser.add_argument('--weights', type=str, default='yolo11s.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--optimizer', type=str, default='auto')
    parser.add_argument('--lr0', type=float, default=0.0043)
    parser.add_argument('--project', type=str, default='runs/train')
    parser.add_argument('--name', type=str, default='LMSAN')
    parser.add_argument('--resume', type=bool, default=False)
    return parser.parse_args()
def main():
    args = parse_args()
    model = YOLO(args.model)
    if args.weights:
        model = model.load(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        amp=args.amp,
        optimizer=args.optimizer,
        lr0=args.lr0,
        project=args.project,
        name=args.name,
        resume=args.resume
    )
if __name__ == '__main__':
    main()