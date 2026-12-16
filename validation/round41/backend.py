def place(model,inputs):
    return model.cuda(),{k:v.cuda() for k,v in inputs.items()}
