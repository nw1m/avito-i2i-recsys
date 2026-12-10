import argparse
import subprocess
import sys
from pathlib import Path

def run(*args):
    print('>', ' '.join(map(str,args)), flush=True)
    subprocess.run(list(map(str,args)), check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--work', type=Path, default=Path('work'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    work, data, output = args.work.resolve(), args.data.resolve(), args.output.resolve()
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    run(sys.executable, root/'prepare.py', '--data', data, '--work', work)
    run('g++', '-O3', '-std=c++17', '-pthread', root/'candidates.cpp', '-o', work/'candidates')
    for split in ('train4','train3','train','valid'):
        run(work/'candidates', work, split)
    run(sys.executable, root/'rank.py', 'train', '--data', data, '--work', work, '--output', output)
    run(work/'candidates', work, 'test')
    run(sys.executable, root/'rank.py', 'predict', '--data', data, '--work', work, '--output', output)
    run(sys.executable, root/'check.py', '--data', data, '--output', output)

if __name__ == '__main__':
    main()
