import pooch
from pathlib import Path
import zarr
from zarr.storage import ZipStore

data_home = Path(__file__).parent.resolve()

RAWS = pooch.create(
    path=data_home.joinpath("poochRaws"),
    base_url="http://0.0.0.0:9000/raw",
    registry={ # no hash to avoid long checks
        "DoubleCamLCLS_2026-04-08_Run01_LorainePlumel.zarr.zip": None,
        "DoubleCamLCLS_2026-04-08_Run02_LorainePlumel.zarr.zip": None,
        "DoubleCamLCLS_2026-04-08_Run03_LorainePlumel.zarr.zip": None,
        "DoubleCamLCLS_2026-04-08_Run04_LorainePlumel.zarr.zip": None,
        "DoubleCamLCLS_2026-04-08_Run05_LorainePlumel.zarr.zip": None,
        "DoubleCamLCLS_2026-04-03_Run02_KateChuck.zarr.zip": None,
        "DoubleCamLCLS_2026-04-03_Run03_KateChuck.zarr.zip": None, # BAD RECORDING : out of focus
        "DoubleCamLCLS_2026-04-03_Run05_LucChuck.zarr.zip": None,  # BAD RECORDING : out of focus
        "DoubleCamLCLS_2026-04-03_Run06_SamChuck.zarr.zip": None,  # BAD RECORDING : plane switch mid recording
        "runs.yaml": "md5:4ab378587df87365502e2f1a62b839ee",
    },
    allow_updates=False,
)

PREPROCESSEDS = pooch.create(
    path=data_home.joinpath("poochPreprocessed"),
    base_url="http://0.0.0.0:9000/preprocessed",
    registry={ # no hash to avoid long checks
        "DoubleCamLCLS_2026-04-08_Run01_LorainePlumel.h5": None,
        "DoubleCamLCLS_2026-04-08_Run02_LorainePlumel.h5": None,
        "DoubleCamLCLS_2026-04-08_Run03_LorainePlumel.h5": None,
        "DoubleCamLCLS_2026-04-08_Run04_LorainePlumel.h5": None,
        "DoubleCamLCLS_2026-04-08_Run05_LorainePlumel.h5": None,
        "DoubleCamLCLS_2026-04-03_Run02_KateChuck.h5": None,
        "DoubleCamLCLS_2026-04-03_Run03_KateChuck.h5": None, # BAD RECORDING : out of focus
        "DoubleCamLCLS_2026-04-03_Run05_LucChuck.h5": None,  # BAD RECORDING : out of focus
        "DoubleCamLCLS_2026-04-03_Run06_SamChuck.h5": None,  # BAD RECORDING : plane switch mid recording
    },
    allow_updates=False,
)

PRECOMPUTES = pooch.create(
    path=data_home.joinpath("poochPrecomputes"),
    base_url="http://0.0.0.0:9000/precomputes",
    registry={
        "Fig_Correlations.h5.precp": "md5:08300bfe2226b72623e0b8d280aabafb",
        "Fig_Applications.h5.precp": "md5:71ee777d932282190e767e3008ce8b82",
        "Fig_Structural.h5.precp"  : "md5:c36111ed9bb57f2af7346913763b170f",
    },
    allow_updates=False,
)



def datapath_generic(thepooch:pooch.core.Pooch, filename:str, **kwargs):
    return thepooch.fetch(
        filename,
        progressbar=True,
        **kwargs
    )

def datapath_precomputes(filename:str):
    return datapath_generic(PRECOMPUTES, filename)

def datapath_raws(filename:str):
    return datapath_generic(RAWS, filename)
    
def datapath_preprocessed(filename:str):
    return datapath_generic(PREPROCESSEDS, filename)

def load_raw(filename:str):
    path = datapath_raws(filename)
    store = ZipStore(path, mode="r")
    arr = zarr.open(
        store=store,
        path=filename[:-4],
        mode="r",
    )
    return arr