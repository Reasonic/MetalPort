def deploy(pipe,initial):
    return pipe.to("cuda"),initial.cuda()
