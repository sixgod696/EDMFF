import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .weak_eval import model_at,tensor
from .train_biped import load,pairs,shift
from .fusion_fast import remove_identity_shuffle
from .weak_eval import old_record

p=argparse.ArgumentParser(description='Verify baseline fast path on 50 clean and 10 dark BIPED frames')
for name in ('root','weights','prior','output'):
 p.add_argument(name,type=Path)
a=p.parse_args()
torch.set_num_threads(2)
weights=a.weights
models=[model_at(weights,'baseline',41),remove_identity_shuffle(model_at(weights,'baseline',41))]
data=pairs(a.root,'test')
threshold=old_record(a.prior,41)['results']['baseline']['dev']['clean']['threshold']
n=equal=diff=0; maxerr=0.
with torch.inference_mode():
 for i,p in enumerate(data):
  rgb,_=load(p)
  for im in ([rgb,shift(rgb,np.random.default_rng(12170+i))] if i%5==0 else [rgb]):
   t=tensor(im)
   x,y=[m(t)[-1] for m in models]
   torch.testing.assert_close(x,y,atol=1e-6,rtol=1e-6)
   n+=1
   equal+=torch.equal(x,y)
   maxerr=max(maxerr,float((x-y).abs().max()))
   diff+=int(((x.sigmoid()>=threshold)!=(y.sigmoid()>=threshold)).sum())
assert diff==0
a.output.write_text(json.dumps(dict(inputs=n,bitwise_equal_logits=equal,max_abs_error=maxerr,threshold=threshold,mask_pixels_differing=diff),indent=2)+'\n')
print(n,equal,maxerr,diff,flush=True)
