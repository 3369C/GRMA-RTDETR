import warnings
warnings.filterwarnings('ignore')
import torch
from ultralytics import RTDETR

if __name__ == '__main__':
    # choose your yaml file
    # model = RTDETR(r'轻量化改进7.yaml')
    model = RTDETR(r'D:\RTDETR-20240902\RTDETR-main\ultralytics\cfg\models\rt-detr\rtdetr-GLSA.yaml')
    model.model.eval()
    model.info(detailed=True)
    try:
        model.profile(imgsz=[640, 640])
    except Exception as e:
        print(e)
        pass
    print('after fuse:', end='')
    model.fuse()