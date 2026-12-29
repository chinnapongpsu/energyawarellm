"""Frozen bert-base-uncased in NumPy. Requires the locally cached Hugging Face checkpoint."""
import csv, re, sys
from pathlib import Path
import numpy as np
from scipy.special import erf,softmax
from safetensors import safe_open
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent
def encode(ids):
    def linear(x,k):
        return x @ weights[k+'.weight'].T + weights[k+'.bias']
    def norm(x,k):
        u=x-x.mean(axis=-1,keepdims=True)
        return u/np.sqrt((u*u).mean(axis=-1,keepdims=True)+1e-12)*weights[k+'.gamma']+weights[k+'.beta']
    def heads(z):
        return z.reshape(len(ids),12,64).transpose(1,0,2)
    e='bert.embeddings.'
    x=weights[e+'word_embeddings.weight'][ids]+weights[e+'token_type_embeddings.weight'][0]
    x=norm(x+weights[e+'position_embeddings.weight'][:len(ids)],e+'LayerNorm')
    for j in range(12):
        name=f'bert.encoder.layer.{j}.'
        q,k,v=[heads(linear(x,name+'attention.self.'+p)) for p in ('query','key','value')]
        att=softmax(q @ k.transpose(0,2,1)/8,axis=-1) @ v
        z=att.transpose(1,0,2).reshape(len(ids),768)
        x=norm(x+linear(z,name+'attention.output.dense'),name+'attention.output.LayerNorm')
        z=linear(x,name+'intermediate.dense')
        z=0.5*z*(1+erf(z/np.float32(np.sqrt(2))))
        x=norm(x+linear(z,name+'output.dense'),name+'output.LayerNorm')
    return x[1:-1].mean(axis=0)

if __name__=='__main__':
    checkpoint,source=map(Path,sys.argv[1:3])
    tokenizer=Tokenizer.from_file(str(checkpoint/'tokenizer.json'))
    tokenizer.enable_truncation(max_length=256)
    with safe_open(checkpoint/'model.safetensors',framework='np') as store:
        weights={k:store.get_tensor(k) for k in store.keys() if k.startswith('bert.')}
    with source.open() as f:
        items=sorted(csv.DictReader(f),key=lambda r:r['question'])
    assert len(items)==100 and len(set(x['text'] for x in items))==100
    vectors=[]
    for i,r in enumerate(items):
        txt=r['text']
        ids=tokenizer.encode(txt).ids
        assert ids[0]==101 and ids[-1]==102
        vectors.append(encode(ids))
        if (i+1)%10==0: print('encoded',i+1,flush=True)
    Z=np.stack(vectors)
    assert Z.shape==(100,768) and np.isfinite(Z).all()
    np.save(root/'data'/'bert_mean.npy',Z)
    with (root/'data'/'features.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['question','hosted_id','words','numbers','punctuation'])
        for r in items:
            t=r['text']
            w.writerow([r['question'],r['hosted_id'],len(t.split()),len(re.findall(r'\d+',t)),t.count('.')+t.count('?')])
