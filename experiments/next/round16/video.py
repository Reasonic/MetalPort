from run import B
import cv2,numpy as np
f=B/'dog.avi'
x=cv2.imread(str(B/'yolo/assets/dog.jpg'))
if not f.exists():
    writer=cv2.VideoWriter(str(f),cv2.VideoWriter_fourcc(*'FFV1'),5.,x.shape[1::-1])
    assert writer.isOpened()
    writer.write(x)
    writer.release()
cap=cv2.VideoCapture(str(f))
assert np.array_equal(cap.read()[1],x) and not cap.read()[0]
cap.release()
