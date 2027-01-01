"""mosaic.sample with the WS-B registry (new LoRAs + local full FLUX transformers). Same CLI as mosaic.sample:

python -m mosaic.backbones.sample_v3 --family flux --members base,pickscore_shi --bench diversity_v3 --n 16 ...
python -m mosaic.backbones.sample_v3 --family flux --members srpo_tc --full srpo_tc --bench diversity_v3 --n 16 ...
"""
import sys

from . import registry
from .. import sample


def main(argv=None):
    sample.Family = registry.FamilyV3       # sample.main instantiates the module-level name
    return sample.main(argv)


if __name__ == "__main__":
    sys.exit(main())
