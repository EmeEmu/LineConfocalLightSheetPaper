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
        "DoubleCamLCLS_2026-04-03_Run03_KateChuck.zarr.zip": None,
        "DoubleCamLCLS_2026-04-03_Run05_LucChuck.zarr.zip": None,
        "DoubleCamLCLS_2026-04-03_Run06_SamChuck.zarr.zip": None, # bad recording
        "runs.yaml": "md5:f6b86cba1a250ec435db6fa9f645ff42",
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
        "DoubleCamLCLS_2026-04-03_Run03_KateChuck.h5": None,
        "DoubleCamLCLS_2026-04-03_Run05_LucChuck.h5": None,
        "DoubleCamLCLS_2026-04-03_Run06_SamChuck.h5": None, # bad recording
    },
    allow_updates=False,
)

PRECOMPUTES = pooch.create(
    path=data_home.joinpath("poochPrecomputes"),
    base_url="http://0.0.0.0:9000/precomputes",
    registry={
        "Fig_Correlations.h5.precp": "md5:1c1a116cb77cdf12f68773c8dedfe159",
        "Fig_Applications.h5.precp": "md5:29b74e757318fd7635d498419197898e",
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