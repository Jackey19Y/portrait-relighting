"""Fit a generic MediaPipe mesh with weak perspective, without using test ROIs."""
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import LinearNDInterpolator
from src.evaluation.polar_lr import sha256


def mesh_surface(n, face, mask):
    path = Path('weights/geometry/canonical_face_model.obj')
    if sha256(path) != '8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618':
        raise ValueError('Unexpected mesh')
    verts = np.array([line.split()[1:4] for line in path.read_text().splitlines()
                      if line.startswith('v ')],float)
    anchors = np.array([verts[[33,133]].mean(0),verts[[362,263]].mean(0),*verts[[1,61,291]]])
    points = face[4:14].reshape(5,2)
    scale = np.linalg.norm(points[1]-points[0])/np.linalg.norm(anchors[1]-anchors[0])

    def project(p, vertices):
        return (vertices@cv2.Rodrigues(p[:3])[0].T)*[p[3],-p[3],p[3]]+[p[4],p[5],0]

    def errors(p):
        return np.r_[(project(p,anchors)[:,:2]-points).ravel()/scale,.45*p[:3]]

    fit = least_squares(errors,[0.,0.,0.,scale,*points[2]])
    xyz = project(fit.x,verts)
    if fit.x[3]<=0 or np.sqrt(np.mean(errors(fit.x)[:10]**2))>1.0:
        raise ValueError('Check landmark fit')
    y,x = np.indices(mask.shape)
    depth = LinearNDInterpolator(xyz[:,:2],xyz[:,2])(x,y)
    valid = np.isfinite(depth)
    blur = lambda v: cv2.GaussianBlur(v,(0,0),float(face[2]*.035))
    support = blur(valid.astype(float))
    dy,dx = np.gradient(blur(np.nan_to_num(depth))/np.maximum(support,1e-6))
    normal = np.stack([-dx,dy,np.ones_like(dx)],axis=-1)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    result = n+.5*(mask*support)[...,None]*(normal-n)
    return (result/np.linalg.norm(result,axis=-1,keepdims=True)).astype(np.float32)
