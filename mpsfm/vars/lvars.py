from pathlib import Path

from .gvars import ROOT

SMERF_DATA_DIR = Path(ROOT, "local/benchmarks/smerf/data")
SMERF_CACHE_DIR = Path(ROOT, "local/benchmarks/smerf/cache_dir")
SMERF_EXP_DIR = Path(ROOT, "local/benchmarks/smerf/experiments")

ETH3D_DATA_DIR = Path(ROOT, "local/benchmarks/eth3d/data")
ETH3D_CACHE_DIR = Path(ROOT, "local/benchmarks/eth3d/cache_dir")
ETH3D_EXP_DIR = Path(ROOT, "local/benchmarks/eth3d/experiments")

SCANNETPP_DATA_DIR = Path(ROOT, "local/benchmarks/scannetpp/data")
SCANNETPP_CACHE_DIR = Path(ROOT, "local/benchmarks/scannetpp/cache_dir")
SCANNETPP_EXP_DIR = Path(ROOT, "local/benchmarks/scannetpp/experiments")

REPLICA_DATA_DIR = Path(ROOT, "local/benchmarks/replica/data")
REPLICA_CACHE_DIR = Path(ROOT, "local/benchmarks/replica/cache_dir")
REPLICA_EXP_DIR = Path(ROOT, "local/benchmarks/replica/experiments")

TUM_DATA_DIR = Path(ROOT, "local/benchmarks/tum/data")
TUM_CACHE_DIR = Path(ROOT, "local/benchmarks/tum/cache_dir")
TUM_EXP_DIR = Path(ROOT, "local/benchmarks/tum/experiments")
