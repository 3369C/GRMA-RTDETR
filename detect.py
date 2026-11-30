import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR(r'D:\ossupdown\AAARTDETR训练结果过程保存\r18全模块改进0.90\weights\last.pt') # select your model.pt path
    model.predict(source=0,
                  conf=0.25,
                  project='runs/detect',
                  name='exp',
                  save=True,
                  # show=True,
                #   visualize=True # visualize model features maps
                  )