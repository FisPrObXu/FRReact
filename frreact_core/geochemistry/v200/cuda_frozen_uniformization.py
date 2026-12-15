"""Apply the frozen advection semigroup in binary64 on CUDA.

For P = I + G/lambda, exp(tG) is the mean of P**N for Poisson N.
The inlet term is added in each virtual step. Outlet exposure is a
separate sum with weights P(N > j)/lambda at virtual step j.
"""
from ctypes import c_double, c_int
import hashlib
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
from scipy import sparse


BACKEND='cuda_uniformization_binary64'


def poisson_coefficients(mean):
    """Compute Poisson weights from their mode without cancellation."""
    if mean==0.:
        return np.array([1.]),np.array([0.])
    largest=math.ceil(mean+14*math.sqrt(1+mean)+32)
    mode=int(mean)
    terms=np.empty(largest+1)
    terms[mode]=1.
    for k in range(mode,0,-1):
        terms[k-1]=terms[k]*k/mean
    for k in range(mode,largest):
        terms[k+1]=terms[k]*mean/(k+1)
    # Successive terms beyond the truncation decay at least geometrically.
    ratio=mean/(largest+1)
    total=math.fsum(terms)
    tail_bound=terms[-1]*ratio/((1-ratio)*total)
    if tail_bound>1e-17:
        raise ArithmeticError('未达到冻结输运泊松尾端误差预算')
    weights=terms/total
    return weights,np.r_[np.cumsum(weights[:0:-1])[::-1],0.]


class FrozenCUDA:
    """Immutable device copy of one qualified graph and its outlet weights."""

    def __init__(self,generator,outflow,*,retain_workspace=False,face_rates=None):
        from numba import cuda
        from numba.cuda.cudadrv import driver

        self.cuda=cuda
        self.launch=driver.launch_kernel
        self.zero_device=driver.device_memset
        self.retain_workspace=retain_workspace
        self._workspace=None
        self._workspace_lock=Lock()
        self.rate=np.asarray(outflow,float)
        self.face_rates=face_rates
        self.lambda_s=float(np.nextafter(np.max(-generator.diagonal()),np.inf))
        if not np.isfinite(self.lambda_s) or self.lambda_s<=np.finfo(float).tiny:
            raise ValueError('CUDA 冻结图需要正通量')
        transition=(sparse.eye(len(outflow),format='csr')+generator/self.lambda_s).tocsr()
        transition.sort_indices()
        if np.any(transition.data<0):
            raise ValueError('冻结图虚拟转移矩阵含负权重')
        context=cuda.current_context()
        device=cuda.get_current_device()
        major,minor=device.compute_capability
        arch=f'sm_{major}{minor}'
        source=Path(__file__).with_name('frozen_uniformization.cu')
        with TemporaryDirectory(prefix='ctpro-freeze-cuda-') as directory:
            ptx=Path(directory)/'kernel.ptx'
            command=['clang++','-x','cuda',f'--cuda-gpu-arch={arch}','--cuda-device-only',
                     '-nocudainc','-nocudalib','-O3','-ffp-contract=off','-S',str(source),'-o',str(ptx)]
            subprocess.run(command,check=True,capture_output=True,text=True,timeout=45)
            compiled=ptx.read_bytes()
        self.identity=dict(backend=BACKEND,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                           ptx_sha256=hashlib.sha256(compiled).hexdigest(),compute_capability=arch,
                           device=device.name.decode() if isinstance(device.name,bytes) else device.name)
        self.module=context.create_module_ptx(compiled)
        self.function=self.module.get_function('propagate').handle
        self.offsets=cuda.to_device(transition.indptr.astype(np.int32,copy=False))
        self.indices=cuda.to_device(transition.indices.astype(np.int32,copy=False))
        self.weights=cuda.to_device(transition.data)
        self.out_rates=cuda.to_device(self.rate)
        self.stream=context.get_default_stream().handle

    def integrate(self,concentration,source,dt):
        if not self.retain_workspace:
            return self._integrate(concentration,source,dt)
        with self._workspace_lock:
            return self._integrate(concentration,source,dt)

    def _integrate(self,concentration,source,dt):
        # The cap keeps the Poisson accumulation finite and bounds the
        # number of CUDA submissions without altering the physical interval.
        chunks=max(1,math.ceil(dt*self.lambda_s/800))
        force=np.ascontiguousarray(source/self.lambda_s)
        c=np.ascontiguousarray(concentration)
        if self.retain_workspace:
            if self._workspace is None or self._workspace[0].shape!=c.shape or self._workspace[0].dtype!=c.dtype:
                self._workspace=tuple(self.cuda.device_array(c.shape,dtype=c.dtype) for _ in range(5))
            x,source,result,other,temp_result=self._workspace
            source.copy_to_device(force)
            x.copy_to_device(c)
        else:
            source=self.cuda.to_device(force)
            x=self.cuda.to_device(c)
            result=self.cuda.device_array_like(x)
            other=self.cuda.device_array_like(x)
            temp_result=self.cuda.device_array_like(x)
            zeros=np.zeros(concentration.shape)
        outlet=np.zeros(concentration.shape[1])
        faces=() if self.face_rates is None else np.zeros((self.face_rates.shape[0],concentration.shape[1]))
        budget=dt/chunks
        weights,tail=poisson_coefficients(budget*self.lambda_s)
        for _ in range(chunks):
            if self.retain_workspace:
                self.zero_device(result,0,result.nbytes)
                self.zero_device(temp_result,0,temp_result.nbytes)
            else:
                result.copy_to_device(zeros)
                temp_result.copy_to_device(zeros)
            self._advance(x,other,result,temp_result,source,weights,tail)
            exposure=temp_result.copy_to_host()
            outlet+=self.rate@exposure
            if self.face_rates is not None:
                faces+=self.face_rates@exposure
            x,result=result,x
        terminal=x.copy_to_host()
        if self.face_rates is None:
            return terminal,outlet
        return terminal,outlet,faces

    def _advance(self,x,other,result,exposure,source,weights,tail):
        n,k=x.shape
        ptr=lambda a:a.device_ctypes_pointer
        const=[c_int(n),c_int(k),ptr(self.offsets),ptr(self.indices),ptr(self.weights),ptr(source),ptr(self.out_rates)]
        block=128
        for j,(probability,survival) in enumerate(zip(weights,tail,strict=True)):
            args=const+[ptr(x),ptr(other),ptr(result),ptr(exposure),c_double(probability),
                        c_double(survival/self.lambda_s),c_int(j+1<len(weights))]
            self.launch(self.function,(n*k+block-1)//block,1,1,block,1,1,0,self.stream,args)
            x,other=other,x
