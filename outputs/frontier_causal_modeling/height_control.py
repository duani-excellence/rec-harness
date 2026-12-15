"""Post-teacher experimental-design check outside training/test; no access from any predictor."""
from experiments import PRO,read,test_lock,save,now
from tower_lab import batch
if __name__=='__main__':
    assert (PRO/'prediction_lock.json').exists() and (PRO/'mechanism_forecasts.json').exists()
    test_lock()
    jobs=read(PRO/'diagnostics.json')['height']
    batch([r for r in jobs if 'parent' not in r],4)
    batch([r for r in jobs if 'parent' in r],4)
    save(PRO/'height_complete.json',dict(utc=now(),count=len(jobs)))
