import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR('RTDETR-MUSFBK-ASFFOURHEAD.yaml')
    # model.load('') # loading pretrain weights
    model.train(data='dataset/data.yaml',
                cache=False,
                imgsz=640,
                epochs=160,
                batch=12,
                workers=0,      # Windows 上用 GPU 训练建议设为 0
                device=0,       # 这里改成 0 就代表使用第一张 GPU
                # resume='', # last.pt path
                project='runs/train',
                name='exp',
                )