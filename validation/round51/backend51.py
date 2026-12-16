def deploy(transformer,decoder,context,latent):
    return transformer.to("cuda"),decoder.to("cuda"),context.cuda(),latent.cuda()
