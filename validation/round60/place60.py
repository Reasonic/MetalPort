def place(dit,vae,prompt,latent):
    return dit.to("cuda"),vae.cuda(),prompt.cuda(),latent.to("cuda")
