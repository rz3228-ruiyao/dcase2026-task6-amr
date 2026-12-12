"""Start or resume refiner_v1. Never runs the official development-test set."""
from study import *
import traceback

def main():
    plan=freeze()
    event('preflight',plan=plan)
    import fit,torch
    fit.run(['D1'])
    torch.cuda.empty_cache()
    # Hooks are sealed by the design session after the joint runner passes its checks.
    ready=OUT/'joint_ready.json'
    if not ready.exists(): event('waiting_joint')
    while not ready.exists():
        healthy()
        time.sleep(10)
    receipt=read(ready)
    assert receipt['plan']==plan
    for filename in ('joint.py','analyse_refiner.py'):
        assert digest(HERE/filename)==receipt[filename]
    import joint,analyse_refiner
    joint.run()
    analyse_refiner.report(False)
    event('joint_complete')
    torch.cuda.empty_cache()
    fit.run(list(ARMS)[1:])
    analyse_refiner.report(True)
    write(OUT/'COMPLETE.json',dict(plan=plan,code=receipt,results=digest(OUT/'results.json'),refiners=96,rerankers=48))
    event('complete',refiners=96,rerankers=48)

if __name__=='__main__':
    acquire()
    try: main()
    except BaseException as e:
        event('stopped' if str(e)=='STOP_REQUESTED' else 'error',reason=repr(e)[:600])
        traceback.print_exc()
        raise
