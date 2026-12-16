from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from torch.nn.attention.flex_attention import AuxRequest


def run(q,k,v,slopes,doc):
    def within(b,h,i,j):
        return (i>0) & (doc[b,i]==doc[b,j]) & (i>=j)
    def penalty(s,b,h,i,j):
        return s + slopes[h]*(j-i)
    blocks=create_block_mask(within,q.size(0),None,q.size(2),k.size(2),device=q.device,BLOCK_SIZE=(16,32))
    return flex_attention(q,k,v,score_mod=penalty,block_mask=blocks,enable_gqa=True,
                          return_aux=AuxRequest(lse=True,max_scores=True))
