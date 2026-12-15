"""Repeat all blinded numerical predictions from the immutable training files, without physics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import argparse
import predict

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    dest=p.parse_args().out
    dest.mkdir(parents=True,exist_ok=False)
    original=predict.OUT
    original_write=predict.write
    def isolated_write(path,data):
        if path.name=='prediction_lock.json':
            path=dest/'prediction_lock.json'
        original_write(path,data)
    predict.write=isolated_write
    predict.OUT=dest/'predictions'
    predict.forecast()
    checked=[]
    for f in sorted(original.glob('*.json')):
        if f.name!='costs.json':
            assert predict.sha(f)==predict.sha(predict.OUT/f.name)
            checked.append(f.name)
    original_write(dest/'numerical_checks.json',dict(exact=True,outputs=checked,online_model_calls=0))
    print('Exact numerical predictions:',len(checked))
if __name__=='__main__':main()
