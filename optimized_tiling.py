"""Boundary-aware tiling with the same context limit and fewer CNN calls."""
import numpy as np


def _axis_cores(length, tile_size, halo):
    """Spend unused boundary halo budget on useful output pixels."""
    limit=tile_size+2*halo; start=0; cores=[]
    while start<length:
        context_start=max(0,start-halo)
        context_end=min(length,context_start+limit)
        end=length if context_end==length else context_end-halo
        cores.append((start,end,context_start,context_end)); start=end
    return cores


def denoise_tiled_optimized(backend,image,sigma,tile_size=256,halo=192,return_info=False):
    image=np.asarray(image,dtype='float32')
    if image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<1 or not np.isfinite(image).all():
        raise ValueError('Expected nonempty finite HWC RGB image')
    if not isinstance(tile_size,int) or isinstance(tile_size,bool) or tile_size<8 or tile_size%8:
        raise ValueError('tile_size must be a positive multiple of8')
    if not isinstance(halo,int) or isinstance(halo,bool) or halo<0 or halo%8:
        raise ValueError('halo must be a nonnegative multiple of8')
    if not np.isfinite(sigma) or not 0<=sigma<=1:
        raise ValueError('sigma must be in [0,1]')
    h,w=image.shape[:2]; output=np.empty_like(image); boxes=[]
    for sy,ey,y0,y1 in _axis_cores(h,tile_size,halo):
        for sx,ex,x0,x1 in _axis_cores(w,tile_size,halo):
            restored=backend.denoise(image[y0:y1,x0:x1],sigma)
            output[sy:ey,sx:ex]=restored[sy-y0:ey-y0,sx-x0:ex-x0]
            boxes.append([y0,y1,x0,x1])
    info=dict(cnn_calls=len(boxes),input_limit=tile_size+2*halo,
              max_input_shape=[max(b[1]-b[0] for b in boxes),max(b[3]-b[2] for b in boxes)],
              context_boxes=boxes,note='Interior core width is tile_size; boundary cores reuse unused halo budget. CNN context bound is unchanged.')
    return (output,info) if return_info else output
