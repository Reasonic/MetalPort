def place(dit, vae, prompt, mask, z):
    return dit.to('cuda'), vae.cuda(), prompt.cuda(), mask.to('cuda'), z.to('cuda')
