#!/usr/bin/env python3
"""Compare binary BCH and byte-wise Reed-Solomon guaranteed-correctability.

Input CSV: two 0/1 tables (programmed and predicted), separated by a blank
column, with matching position headers and population IDs.

Models independent position- and state-specific FNR/FPR (Jeffreys smoothing by
 default). No empirical correlation bootstrap. This estimates guaranteed
correctability, NOT actual decoding. A bit's position cycles over the input
columns across the encoded stream; RS uses systematic GF(256) encoding.

Usage:
  python ecc_simulation.py input.csv --trials 10000
  python ecc_simulation.py input.csv --codes bch --trials 1000
"""
import argparse, csv, math
from pathlib import Path
from statistics import NormalDist
import numpy as np

def load_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError('Empty CSV')
    header = rows[0]
    sep = [i for i, x in enumerate(header) if not x.strip()]
    if len(sep) != 1:
        raise ValueError('Expected exactly one empty separator column')
    s = sep[0]
    if not header[1:s] or header[1:s] != header[s+2:]:
        raise ValueError('Position labels differ between tables')
    a, b = [], []
    for line, row in enumerate(rows[1:], 2):
        if not any(x.strip() for x in row):
            continue
        if len(row) != len(header) or row[0] != row[s+1]:
            raise ValueError(f'Invalid row or mismatched sample IDs at line {line}')
        left, right = row[1:s], row[s+2:]
        if any(x not in ('0', '1') for x in left+right):
            raise ValueError(f'Nonbinary or missing bit at line {line}')
        a.append([int(x) for x in left]); b.append([int(x) for x in right])
    if not a:
        raise ValueError('No data rows')
    return np.array(a, dtype=np.uint8), np.array(b, dtype=np.uint8)

# GF(256) with primitive polynomial 0x11d.
EXP = [0]*512
LOG = [0]*256
v = 1
for i in range(255):
    EXP[i] = v; LOG[v] = i
    v <<= 1
    if v & 256:
        v ^= 0x11d
for i in range(255,512):
    EXP[i] = EXP[i-255]

def mul(a,b):
    return 0 if a == 0 or b == 0 else EXP[LOG[a]+LOG[b]]

def generator(nsym):
    g = [1]
    for i in range(nsym):
        nxt = [0]*(len(g)+1)
        root = EXP[i]
        for j,c in enumerate(g):
            nxt[j] ^= c
            nxt[j+1] ^= mul(c,root)
        g = nxt
    return g

def rs_encode(data, nsym, g):
    # Systematic encoding: data followed by parity, length 255.
    out = list(data)+[0]*nsym
    for i in range(len(data)):
        coef = out[i]
        if coef:
            for j in range(1,len(g)):
                out[i+j] ^= mul(g[j],coef)
    return bytes(data)+bytes(out[-nsym:])


def probabilities(programmed, predicted, alpha):
    # Beta(alpha, alpha) smoothing avoids treating observed 0 errors as impossible.
    fn = ((programmed == 1)&(predicted == 0)).sum(axis=0)
    fp = ((programmed == 0)&(predicted == 1)).sum(axis=0)
    n1 = (programmed == 1).sum(axis=0)
    n0 = (programmed == 0).sum(axis=0)
    return (fn+alpha)/(n1+2*alpha), (fp+alpha)/(n0+2*alpha)


def apply_errors(bits, programmed, masks, fnr, fpr, rng, model):
    width = programmed.shape[1]
    n = len(bits)
    pad = (-n) % width
    bits2 = np.pad(bits, (0,pad)).reshape(-1,width)
    p = np.where(bits2 == 1, fnr, fpr)
    if model == 'independent_asymmetric':
        flips = rng.random(bits2.shape) < p
    else:
        # Empirical conditional bootstrap: donor rows are matched on the number
        # of programmed ones; donor errors are copied ONLY where bit states agree.
        # Mismatched positions are filled from state-specific independent model.
        n_ones = programmed.sum(axis=1)
        target_ones = bits2.sum(axis=1)
        donors = np.empty(len(bits2), dtype=int)
        for i, k in enumerate(target_ones):
            dist = np.abs(n_ones.astype(int)-int(k))
            pool = np.flatnonzero(dist == dist.min())
            donors[i] = rng.choice(pool)
        matches = programmed[donors] == bits2
        independent = rng.random(bits2.shape) < p
        flips = np.where(matches, masks[donors].astype(bool), independent)
    return np.bitwise_xor(bits, flips.reshape(-1)[:n].astype(np.uint8))


def wilson_interval(successes, trials, confidence=0.95):
    """Two-sided Wilson score interval for a binomial success probability."""
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    phat = successes / trials
    denom = 1 + z*z/trials
    center = (phat + z*z/(2*trials)) / denom
    half = z * math.sqrt(phat*(1-phat)/trials + z*z/(4*trials*trials)) / denom
    return max(0.0, center-half), min(1.0, center+half)




# Primitive narrow-sense binary BCH of length 255 over GF(2^8), primitive 0x11d.
# Calculate generator via binary cyclotomic cosets and minimal polynomials.
GF_EXP = [0]*510
GF_LOG = [0]*256
x=1
for i in range(255):
    GF_EXP[i]=x; GF_LOG[x]=i
    x <<= 1
    if x & 256: x ^= 0x11d
for i in range(255,510): GF_EXP[i]=GF_EXP[i-255]
def gf_mul(a,b): return 0 if not a or not b else GF_EXP[GF_LOG[a]+GF_LOG[b]]
def bch_generator(t):
    used=set(); factors=[]
    for i in range(1,2*t+1):
        if i in used: continue
        coset=[]; j=i
        while j not in coset:
            coset.append(j); used.add(j); j=(2*j)%255
        poly=[1]
        for e in coset:
            root=GF_EXP[e]
            nxt=[0]*(len(poly)+1)
            for z,v in enumerate(poly):
                nxt[z] ^= v
                nxt[z+1] ^= gf_mul(v,root)
            poly=nxt
        if any(v not in (0,1) for v in poly):
            raise RuntimeError('Nonbinary minimal polynomial')
        factors.append(poly)
    g=[1]
    for poly in factors:
        nxt=[0]*(len(g)+len(poly)-1)
        for i,a in enumerate(g):
            for j,b in enumerate(poly): nxt[i+j] ^= a & b
        g=nxt
    return np.array(g,dtype=np.uint8)
def bch_encode(block, g):
    # Descending coefficients; systematic shortened codeword of len(block)+degree.
    r=len(g)-1
    rem=np.concatenate([block, np.zeros(r,dtype=np.uint8)])
    for i in range(len(block)):
        if rem[i]: rem[i:i+len(g)] ^= g
    return np.concatenate([block,rem[-r:]])

def apply_independent(encoded_bits, fnr, fpr, rng):
    width=len(fnr)
    p=np.where(encoded_bits.astype(bool),
        np.resize(fnr,len(encoded_bits)),np.resize(fpr,len(encoded_bits)))
    return encoded_bits ^ (rng.random(len(encoded_bits))<p).astype(np.uint8)

def evaluate(encoded_bits, lengths, symbols_per_codeword, capacity, is_rs,
             fnr, fpr, rng, trials):
    successes=0
    for _ in range(trials):
        corrupted=apply_independent(encoded_bits,fnr,fpr,rng)
        if is_rs:
            orig=np.packbits(encoded_bits)
            recv=np.packbits(corrupted)
            err=(orig!=recv)
        else:
            err=(encoded_bits!=corrupted)
        offset=0; ok=True
        for length in lengths:
            if np.count_nonzero(err[offset:offset+length])>capacity:
                ok=False;break
            offset+=length
        successes+=ok
    return successes

def run(args):
    programmed,predicted=load_csv(args.input_csv)
    fnr,fpr=probabilities(programmed,predicted,args.smoothing)
    original=programmed.reshape(-1)
    if args.file_bits is not None: original=np.resize(original,args.file_bits)
    nbits=len(original)
    rng=np.random.default_rng(args.seed)
    records=[]
    if args.codes in ('rs','both'):
        # RS 255 symbols maximum; final block shortened.
        data_bytes=np.packbits(original).tobytes()
        for parity in range(args.rs_parity_min,args.rs_parity_max+1,args.rs_parity_step):
            if parity<2 or parity>=255 or parity%2: raise ValueError('RS parity must be even, 2..254')
            k=255-parity; g=generator(parity)
            blocks=[data_bytes[i:i+k] for i in range(0,len(data_bytes),k)]
            codewords=[rs_encode(b,parity,g) for b in blocks]
            lengths=[len(b) for b in codewords]
            encoded=np.unpackbits(np.frombuffer(b''.join(codewords),dtype=np.uint8))
            successes=evaluate(encoded,lengths,8,parity//2,True,fnr,fpr,rng,args.trials)
            records.append(('RS',f'RS(255,{k})',k,parity,parity//2,len(blocks),len(encoded),successes))
    if args.codes in ('bch','both'):
        for t in range(args.bch_t_min,args.bch_t_max+1):
            g=bch_generator(t); parity=len(g)-1; k=255-parity
            if k<=0: continue
            blocks=[original[i:i+k] for i in range(0,nbits,k)]
            codewords=[bch_encode(b,g) for b in blocks]
            lengths=[len(b) for b in codewords]
            encoded=np.concatenate(codewords)
            successes=evaluate(encoded,lengths,1,t,False,fnr,fpr,rng,args.trials)
            records.append(('BCH',f'BCH(255,{k}),t={t}',k,parity,t,len(blocks),len(encoded),successes))
    results=[]
    for typ,name,k,parity,t,blocks,encoded_len,successes in records:
        lo,hi=wilson_interval(successes,args.trials,args.confidence)
        results.append(dict(code=typ,configuration=name,information_units_per_codeword=k,
          parity_units_per_codeword=parity,guaranteed_correctable_errors_per_codeword=t,
          codewords=blocks,information_bits=nbits,encoded_bits=encoded_len,
          intrinsic_overhead_percent=100*parity/k,
          total_overhead_percent=100*(encoded_len-nbits)/nbits,
          trials=args.trials,successful_trials=successes,
          recovery_probability=successes/args.trials,
          recovery_ci_lower=lo,recovery_ci_upper=hi,confidence_level=args.confidence,
          smoothing_alpha=args.smoothing,seed=args.seed))
        print(f'{name}: overhead={results[-1]["total_overhead_percent"]:.2f}% success={successes}/{args.trials}',flush=True)
    with open(args.output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    thresholds=[]
    for code in sorted(set(r['code'] for r in results)):
        subset=[r for r in results if r['code']==code]
        for target in args.targets:
            for criterion,field in [('point_estimate','recovery_probability'),('95pct_CI_lower','recovery_ci_lower')]:
                eligible=[r for r in subset if r[field]>=target]
                best=min(eligible,key=lambda r:r['total_overhead_percent']) if eligible else None
                thresholds.append(dict(code=code,target=target,criterion=criterion,
                   reached=best is not None,
                   configuration=best['configuration'] if best else '',
                   total_overhead_percent=best['total_overhead_percent'] if best else '',
                   estimated_recovery_probability=best['recovery_probability'] if best else '',
                   recovery_ci_lower=best['recovery_ci_lower'] if best else '',
                   recovery_ci_upper=best['recovery_ci_upper'] if best else '',trials=args.trials))
    with open(args.threshold_output,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(thresholds[0]));w.writeheader();w.writerows(thresholds)
    print('Wrote',args.output,'and',args.threshold_output)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input_csv',type=Path)
    ap.add_argument('--codes',choices=['rs','bch','both'],default='both')
    ap.add_argument('--trials',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--smoothing',type=float,default=0.5)
    ap.add_argument('--confidence',type=float,default=0.95)
    ap.add_argument('--file-bits',type=int)
    ap.add_argument('--rs-parity-min',type=int,default=4)
    ap.add_argument('--rs-parity-max',type=int,default=60)
    ap.add_argument('--rs-parity-step',type=int,default=4)
    ap.add_argument('--bch-t-min',type=int,default=1)
    ap.add_argument('--bch-t-max',type=int,default=12)
    ap.add_argument('--targets',type=lambda s:[float(x) for x in s.split(',')],default=[0.95,0.99,0.999])
    ap.add_argument('--output',default='ecc_results.csv')
    ap.add_argument('--threshold-output',default='ecc_overhead_thresholds.csv')
    args=ap.parse_args()
    if args.trials<1 or args.smoothing<0 or not 0<args.confidence<1 or any(not 0<x<1 for x in args.targets): ap.error('Invalid simulation arguments')
    run(args)
