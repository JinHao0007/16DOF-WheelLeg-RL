"""Open or render a saved MXZ or 16DOG clip from this experiment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'transfer_flat'))

from replay import main

if __name__ == '__main__':
    main(ROOT)
