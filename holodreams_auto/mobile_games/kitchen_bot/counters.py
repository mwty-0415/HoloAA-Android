from .image_io import read_image
from pathlib import Path
import cv2,numpy as np

class Counters:
    def __init__(self):
        self.digits={int(p.stem):read_image(str(p),0) for p in (Path(__file__).parent/'digits').glob('*.png')}
    def cards(self,canonical):
        out=[]
        for i in range(3):
            crop=canonical[92:141,648+141*i:689+141*i]
            hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
            blue=(hsv[:,:,0]>85)&(hsv[:,:,0]<110)&(hsv[:,:,1]>100)&(hsv[:,:,2]>150)
            if blue.sum()>180:
                out.append({'remaining':0,'complete':True,'score':1.});continue
            mask=(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)<100).astype(np.uint8)*255
            n,cc,stats,centers=cv2.connectedComponentsWithStats(mask,8)
            valid=[j for j in range(1,n) if stats[j,cv2.CC_STAT_AREA]>60 and stats[j,cv2.CC_STAT_HEIGHT]>15]
            if not valid:out.append({'remaining':None,'complete':False,'score':0.});continue
            idx=max(valid,key=lambda j:stats[j,cv2.CC_STAT_AREA]);x,y,w,h,area=stats[idx]
            a=cv2.resize((cc[y:y+h,x:x+w]==idx).astype(np.uint8)*255,(28,40))
            scores={digit:float(np.mean((a>128)==(ref>128))) for digit,ref in self.digits.items()}
            best=max(scores,key=scores.get)
            out.append({'remaining':best if 1<=best<=6 else None,'complete':False,'score':round(scores[best],3)})
        return out

    def order(self,canonical,x0=1390,x1=1536):
        w_im=canonical.shape[1]
        cx0=max(0,min(w_im,int(x0)))
        cx1=max(cx0+1,min(w_im,int(x1)))
        crop=canonical[134:194,cx0:cx1]
        mask=(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)<100).astype(np.uint8)*255
        n,cc,stats,centers=cv2.connectedComponentsWithStats(mask,8)
        crop_w=crop.shape[1]
        valid=[]
        for j in range(1,n):
            x,y,w,h,area=stats[j]
            if not (area>90 and 23<h<54):
                continue
            # 过滤贴边细竖线或宽块非数字噪点，保证 16:9 0 误识别同时兼容 20:9 右偏数字
            if w<6 or w>44:
                continue
            ratio=w/float(max(1,h))
            if ratio<0.15 or ratio>1.15:
                continue
            if x+w>=crop_w-1 and h>=50 and w<=8:
                continue
            valid.append(j)
        digits=[]
        for idx in sorted(valid,key=lambda j:stats[j,cv2.CC_STAT_LEFT]):
            x,y,w,h,area=stats[idx]
            a=cv2.resize((cc[y:y+h,x:x+w]==idx).astype(np.uint8)*255,(28,40))
            scores={digit:float(np.mean((a>128)==(ref>128))) for digit,ref in self.digits.items()}
            best=max(scores,key=scores.get)
            if scores[best]>.79:digits.append(str(best))
        return int(''.join(digits)) if digits else None
