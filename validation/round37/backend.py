from torch_scatter import scatter_add, scatter_mean


def place(x):
    return x.cuda()
