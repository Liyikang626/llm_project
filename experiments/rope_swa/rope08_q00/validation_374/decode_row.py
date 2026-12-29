from pathlib import Path
from tokenizers import Tokenizer
import numpy as np, hashlib, json
path=Path('/cfs/datasets/course-llm-pretrain/val/megamath-web-pro.bin')
digest=hashlib.sha256(path.read_bytes()).hexdigest()
assert digest=='0010f20b8414841f72f14d63506dadc7c2a39c69eef839aea524890fba529daf'
tokenizer=Tokenizer.from_file('/cfs/tokenizers/course-qwen-tokenizer/tokenizer.json')
x=np.memmap(path,dtype='<u2',mode='r',shape=(64,16385))[1,:16384]
assert 32770 not in x[:-1]
decode=lambda t:tokenizer.decode(t.tolist(),skip_special_tokens=False)
j=np.flatnonzero(x[374:]!=x[:-374])+374
assert (j>=512).sum()==52

assert decode(x[371:745]).startswith('The PRICE function')
assert np.array_equal(x[371:],np.resize(x[371:745],len(x)-371))
from pathlib import Path
for name,arr in [('full_row',x),('period_374',x[371:745])]:
    Path(name+'.txt').write_text(decode(arr),encoding='utf-8')
