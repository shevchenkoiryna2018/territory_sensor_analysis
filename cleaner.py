import numpy as np


def clean_sector(sector: np.ndarray) -> None:
    median = np.nanmedian(sector)

    if np.isnan(median):
        return

    invalid_mask = (np.abs(sector - median) > 10) & ~np.isnan(sector)

    sector[invalid_mask] = median


def clean_all_sectors(all_sectors: np.ndarray) -> None:
    for row in range(all_sectors.shape[0]):
        for col in range(all_sectors.shape[1]):
            clean_sector(all_sectors[row, col])
