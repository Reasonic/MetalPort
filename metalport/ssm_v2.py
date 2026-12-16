"""Mamba 2.x normalization argument order. Reject parallel heads and dropout."""
from . import ssm
from .runtime import Unsupported
from .ssm import RMSNorm


def layer_norm_fn(x,weight,bias,residual=None,x1=None,weight1=None,bias1=None,eps=1e-6,
                  dropout_p=0.,rowscale=None,prenorm=False,residual_in_fp32=False,
                  is_rms_norm=False,return_dropout_mask=False):
    if any(v is not None for v in (x1,weight1,bias1,rowscale)) or dropout_p or return_dropout_mask:
        raise Unsupported("Only single-branch inference normalization is supported")
    return ssm.layer_norm_fn(x,weight,bias,residual,eps,prenorm,residual_in_fp32,is_rms_norm)


def rms_norm_fn(x,weight,bias,residual=None,x1=None,weight1=None,bias1=None,eps=1e-6,
                dropout_p=0.,rowscale=None,prenorm=False,residual_in_fp32=False,return_dropout_mask=False):
    return layer_norm_fn(x,weight,bias,residual,x1,weight1,bias1,eps,dropout_p,rowscale,prenorm,
                         residual_in_fp32,True,return_dropout_mask)
