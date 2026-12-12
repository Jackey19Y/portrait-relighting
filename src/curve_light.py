"""Optional face-aware directional rendering from the current geometry cache."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from src.contracts import load_stage1
from src.stage1_geometry import load_geometry
from src.stage1_physics import irradiance, shadow_visibility
from src.postprocess import composite, restore_detail, preserve_lighting

DETECTOR = Path(__file__).resolve().parents[1]/'weights/identity/face_detection_yunet_2023mar.onnx'

def reflect(low, xx, yy, nose, axis):
    offset = (xx-nose[0])*axis[0]+(yy-nose[1])*axis[1]
    return cv2.remap(low, xx-2*offset*axis[0], yy-2*offset*axis[1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)



def encode(x):
    return Image.fromarray(np.rint(np.clip(x,0,1)**(1/2.2)*255).astype('uint8'))


def curved(n,face,mask,xx,yy):
    # Convex prior in the eye frame. No evaluation boxes used.
    axis = face[6:8]-face[4:6]
    axis /= np.linalg.norm(axis)
    dx,dy = xx-face[8],yy-face[9]
    u = (axis[0]*dx+axis[1]*dy)/(.60*face[2])
    v = (-axis[1]*dx+axis[0]*dy)/(.75*face[3])
    arc = np.stack([axis[0]*u-axis[1]*v,-axis[1]*u-axis[0]*v,np.ones_like(u)],axis=-1)
    arc /= np.linalg.norm(arc,axis=-1,keepdims=True)
    result = n+.50*mask[...,None]*(arc-n)
    return result/np.maximum(np.linalg.norm(result,axis=-1,keepdims=True),1e-6)


def render_curve(folder, cfg, amount=1., *, neutralize=True, curvature=True):
    if not 0 <= amount <= 1:
        raise ValueError('换光强度应在 0 到 1 之间')
    _,fg,_,_,meta = load_stage1(folder)
    _,n,z = load_geometry(folder,fg.size)
    src = fg.convert('RGB')
    rgb = np.asarray(src)
    a = np.asarray(fg.getchannel('A'),np.float32)/255
    x = (rgb/255)**2.2
    detector = cv2.FaceDetectorYN.create(str(DETECTOR),'',fg.size,.8)
    _,faces = detector.detect(np.ascontiguousarray(rgb[...,::-1]))
    if faces is None:
        raise ValueError('未检测到人脸，请使用清晰的正面肖像。')
    face = max(faces,key=lambda f:f[2]*f[3])
    xx0 = face[8]
    yy,xx = np.indices(a.shape,dtype=np.float32)
    cy = .16*(face[5]+face[7])+.68*face[9]
    radius = np.hypot((xx-xx0)/(.56*face[2]),(yy-cy)/(.44*face[3]))
    def smooth(t):
        t = np.clip(t,0,1)
        return t*t*(3-2*t)
    axis = np.array([1.,0.],np.float32)
    mirror = lambda v: reflect(v,xx,yy,face[8:10],axis)
    y = x @ [.2126,.7152,.0722]
    def blur(v,s):
        return cv2.GaussianBlur(v,(0,0),float(s*face[2]))
    support = blur(a,.055)
    weights = support*(blur(y*a,.055)/np.maximum(support,1e-6))**2
    mask = (1-smooth((radius-.78)/.29))*smooth((weights+mirror(weights))/.001)
    low = blur(y*a,.15)/np.maximum(blur(a,.15),1e-6)
    ev = np.clip(.5*np.log2((mirror(low)+.01)/(low+.01)),-.75,.75)
    inside = (mask>.9)&(a>.95)
    region = inside & (xx-xx0<-.08*face[2])
    delta = float(np.median(ev[region])) if region.any() else 0.
    direction = np.array(meta['light_dir'])
    t = smooth(-np.clip(direction[0]/.6,-1,1)*delta/.12)
    b = np.clip(x*np.exp2(mask*ev*t)[...,None],0,1)
    if not neutralize:
        b = x
    surface = curved(n,face,mask,xx,yy) if curvature else n
    vis = shadow_visibility(z,a,direction,cfg['shadow_steps'])
    sh = np.array(meta['sh_coeffs'])
    light = irradiance(surface,sh)
    ambient = np.minimum(light,np.maximum(sh[0]*(.28209479*np.pi),0))
    gain = .3+(ambient+vis[...,None]*(light-ambient))
    base = encode(b*gain/(1+np.maximum(gain.max(-1,keepdims=True)-1,0)*b.max(-1,keepdims=True)))
    base.save(folder/'curve_prior.png')
    Image.fromarray(((surface+1)*127.5).astype('uint8')).save(folder/'curve_normal.png')
    normal = np.load(folder/'normal_cam.npy')
    detail = restore_detail(base,fg,normal,cfg['detail_alpha'])
    lit = preserve_lighting(detail,fg,surface.astype(np.float16),np.rint(vis*255).astype(float)/255,
                            sh,cfg['lighting_preservation'])
    result = composite(lit,fg,src)
    if amount<1:
        result = encode(x*(1-amount)+(np.asarray(result)/255)**2.2*amount)
    result.save(folder/'relit_clean.png')
    notes = []
    if len(faces)>1:
        notes.append('多人照片仅校正最大人脸')
    if not region.any():
        notes.append('人脸遮罩覆盖不足')
    if inside.any() and np.percentile(y[inside],90)>.65:
        notes.append('高亮区域较多，纹理可能无法恢复')
    if abs(delta)>.25:
        notes.append('原始侧光较强，可能残留旧阴影')
    return ' · '.join(notes) or '未触发曝光或侧光提示'


def native_result(portrait, folder):
    """Transfer a smooth linear-light gain to the original crop, without resampling its texture."""
    from PIL import ImageOps
    with Image.open(portrait) as original:
        src = ImageOps.exif_transpose(original).convert('RGB')
    with Image.open(folder/'fg_rgba.png') as fg:
        guide = fg.convert('RGB')
    with Image.open(folder/'relit_clean.png') as im:
        target = im.convert('RGB')
    scale = min(src.width/guide.width,src.height/guide.height)
    size = tuple(round(d*scale) for d in guide.size)
    crop = ImageOps.fit(src,size,Image.Resampling.LANCZOS) if size!=src.size else src
    def luminance(pic):
        return (np.asarray(pic,dtype=np.float32)/255)**2.2 @ np.array([.2126,.7152,.0722],np.float32)
    def smooth(pic):
        return cv2.GaussianBlur(luminance(pic),(0,0),2.0)
    ratio = np.clip((smooth(target)+.003)/(smooth(guide)+.003),.25,4.)
    gain = cv2.resize(ratio**(1/2.2),size,interpolation=cv2.INTER_LINEAR)
    rgb = np.array(crop)
    for y in range(0,size[1],256):
        band = rgb[y:y+256]
        band[:] = np.rint(np.clip(band*gain[y:y+256,:,None],0,255)).astype('uint8')
    path = folder/'relit_native.png'
    Image.fromarray(rgb).save(path)
    return path
