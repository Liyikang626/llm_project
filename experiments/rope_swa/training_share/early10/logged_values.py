"""Extract scalar values from these two archived offline logs. Check step encodings and each LR."""
from pathlib import Path
import csv,struct
def payload(buf):
    assert buf[:4]==b':SWL'
    i=7
    parts=[]
    while i<len(buf):
        room=32768-i%32768
        if room<7:
            i+=room
            continue
        length,kind=struct.unpack_from('<HB',buf,i+4)
        assert 1<=kind<=4 and length<=room-7 and i+7+length<=len(buf)
        if kind in (1,2):parts.append(b'')
        parts[-1]+=buf[i+7:i+7+length]
        i+=7+length
    return bytes([0]).join(parts)
def readone(buf,key,s):
    j=s
    digits=[]
    while j>=128:
        digits.append((j&127)|128)
        j >>= 7
    target=bytes([10,len(key)])+key+bytes([16,*digits,j,24,1,34])
    parts=buf.split(target)
    assert len(parts)==2,(key,s,len(parts))
    stamp=parts[1]
    x=stamp[1+stamp[0]:]
    assert x[:3]==bytes([42,9,9])
    return struct.unpack_from('<d',x,3)[0]

orig=Path.home()/'projects/assignment-3/trajectory-01b-oeOuUUtx'
rep=Path(__file__).parent
data=[payload(next(base.glob('swanlog/run-*/run-*.swanlab')).read_bytes()) for base in (orig,rep)]
with (rep/'schedule.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['step','lr_47172','lr_186027','val_loss_47172','val_loss_186027'])
    for s in range(1,401):
        lr=[readone(buf,b'train/lr',s) for buf in data]
        assert lr[0]==lr[1]
        loss=[readone(buf,b'val/loss',s) for buf in data] if s in (200,400) else ['','']
        if s in (200,400): print(s,lr,loss)
        out.writerow([s,*lr,*loss])
