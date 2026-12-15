"""Production CUDA driver path with a predeclared, toolkit-free PTX kernel."""
import ctypes
import hashlib
from pathlib import Path

import numpy as np

KERNEL=Path(__file__).with_name('attenuation_cuda.ptx')


def classify_cuda(gray, mask, cuts):
    from numba import cuda
    from numba.cuda.cudadrv import driver

    if gray.dtype.itemsize>4 or gray.size>np.iinfo(np.uint32).max-255:
        raise ValueError('CUDA classification requires at most 32-bit intensity and voxel indices')
    ptx=KERNEL.read_bytes()
    try:
        # Use a context in the current worker thread. The kernel is launched
        # through the installed CUDA driver and does not need NVVM.
        with cuda.gpus[0]:
            ctx=cuda.current_context()
            module=ctx.create_module_ptx(ptx)
            f=module.get_function('attenuation')
            a=cuda.to_device(np.ascontiguousarray(gray,dtype=np.uint32).ravel())
            m=cuda.to_device(np.ascontiguousarray(mask,dtype=np.uint8).ravel())
            t=cuda.to_device(np.ascontiguousarray(cuts,dtype=np.float64))
            b=cuda.device_array_like(np.empty(gray.size,dtype='u1'))
            args=[ctypes.c_uint64(int(x.device_ctypes_pointer.value)) for x in (a,m,t,b)]
            args+= [ctypes.c_uint32(gray.size),ctypes.c_uint32(len(cuts))]
            threads=256
            driver.launch_kernel(f.handle,(gray.size+threads-1)//threads,1,1,threads,1,1,0,0,args)
            result=b.copy_to_host().reshape(gray.shape)
            name=ctx.device.name
            return result,dict(device=name.decode() if isinstance(name,bytes) else str(name),
                               compute_capability=list(ctx.device.compute_capability),
                               kernel_sha256=hashlib.sha256(ptx).hexdigest())
    except Exception as error:
        raise RuntimeError(f'CUDA 分类未能执行: {error}') from error

GAUSSIAN_KERNEL = KERNEL.with_name('gaussian_cuda.ptx')


def gaussian_masked_cuda(gray, mask, sigma, radius):
    """Return the unrounded masked mean at valid voxels."""
    from numba import cuda
    from numba.cuda.cudadrv import driver

    if gray.dtype.itemsize > 4 or gray.size > np.iinfo(np.int32).max - 255:
        raise ValueError('CUDA Gaussian requires at most 32-bit intensity and signed voxel indices')
    ptx = GAUSSIAN_KERNEL.read_bytes()
    signal_mask = np.empty((gray.size, 2), dtype=np.float64)
    signal_mask[:, 0] = np.where(mask, gray, 0).ravel()
    signal_mask[:, 1] = mask.ravel()
    try:
        with cuda.gpus[0]:
            ctx = cuda.current_context()
            module = ctx.create_module_ptx(ptx)
            convolve = module.get_function('convolve')
            required = 2 * signal_mask.nbytes + 8 * sum(2 * r + 1 for r in radius)
            if required > ctx.get_memory_info().free:
                raise ValueError('CUDA Gaussian buffers exceed available GPU memory')
            a = cuda.to_device(signal_mask)
            b = cuda.device_array(signal_mask.shape, dtype=signal_mask.dtype)
            kernels = []
            for axis, (s, r) in enumerate(zip(sigma, radius, strict=True)):
                if not r:
                    continue
                x = np.arange(-r, r + 1, dtype=np.float64)
                weights = np.exp((-0.5 / (s * s)) * (x * x))
                coefficients = cuda.to_device(weights / weights.sum())
                kernels.append(coefficients)
                args = [ctypes.c_uint64(int(v.device_ctypes_pointer.value)) for v in (a, b, coefficients)]
                stride = int(np.prod(gray.shape[axis + 1:]))
                args.extend((ctypes.c_uint32(gray.size), ctypes.c_uint32(stride),
                             ctypes.c_uint32(gray.shape[axis]), ctypes.c_int32(r)))
                driver.launch_kernel(convolve.handle, (gray.size + 255) // 256, 1, 1, 256, 1, 1, 0, 0, args)
                a, b = b, a
            filtered = a.copy_to_host()[mask.ravel()]
            return filtered[:, 0] / filtered[:, 1], dict(
                device=ctx.device.name.decode() if isinstance(ctx.device.name, bytes) else str(ctx.device.name),
                compute_capability=list(ctx.device.compute_capability),
                kernel_sha256=hashlib.sha256(ptx).hexdigest(), device_buffer_bytes=required)
    except Exception as error:
        raise RuntimeError(f'CUDA 高斯预处理未能执行: {error}') from error
