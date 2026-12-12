from train import *
for d in FrozenDataset:
    data=dataset(d)
    for kind in ('robust','assignment','quadratic'):
        model=build(d,kind).train()
        opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        target,obs=draw(data['pools']['train'],np.random.default_rng(0),48)
        assert (target['B']!=obs).any()
        loss=objective(model,target,obs,.5)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        assert norm>0
        opt.step()
        print(d.name,kind,float(loss),float(norm),torch.cuda.max_memory_allocated()/1e9,flush=True)
        del model,opt,loss
