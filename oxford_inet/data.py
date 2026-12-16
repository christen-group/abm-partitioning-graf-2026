from __future__ import annotations

from macro_data import DataWrapper
from macro_data.configuration_utils import default_data_configuration

from .config import CACHE_FILE, COUNTRY_CODES, DATA_SEED, PROXY_COUNTRY_DICT, RAW_DATA_FOLDER


def ensure_cached_datawrapper() -> None:
    """Prepare the shared three-country Oxford/INET input-data cache."""
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

    if CACHE_FILE.exists():
        print(f"\nUsing cached data from: {CACHE_FILE}")
        return

    print("\nPreparing three-country Oxford/INET detailed-industry data...")

    data_configuration = default_data_configuration(
        countries=list(COUNTRY_CODES),
        proxy_country_dict=PROXY_COUNTRY_DICT,
        year=2014,
        aggregate_industries=False,
        single_firm_per_industry=True,
        scale=10_000,
        seed=DATA_SEED,
    )
    datawrapper = DataWrapper.from_config(
        configuration=data_configuration,
        raw_data_path=RAW_DATA_FOLDER,
        single_hfcs_survey=True,
        single_icio_survey=True,
    )
    datawrapper.save(CACHE_FILE)
    print(f"Data saved to: {CACHE_FILE}")


def load_fresh_cached_datawrapper() -> DataWrapper:
    """Load a fresh DataWrapper object from the shared cache."""
    if not CACHE_FILE.exists():
        raise FileNotFoundError(f"Expected cached DataWrapper at {CACHE_FILE}.")

    return DataWrapper.init_from_pickle(CACHE_FILE)
