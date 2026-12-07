import numpy as np
from data_service import BASE_DIR, load_data, create_sectors


def analyze_problems(all_sectors: np.ndarray) -> None:
    results = []

    for row in range(all_sectors.shape[0]):
        for col in range(all_sectors.shape[1]):
            sector = all_sectors[row, col]  # view
            median = np.nanmedian(sector)

            nan_count = np.isnan(sector).sum()

            too_low_count = (
                (sector < median - 10)
                & ~np.isnan(sector)
            ).sum()

            too_high_count = (
                (sector > median + 10)
                & ~np.isnan(sector)
            ).sum()

            invalid_count = nan_count + too_low_count + too_high_count

            sector_index = row * all_sectors.shape[1] + col

            results.append([
                sector_index,
                nan_count,
                too_low_count,
                too_high_count,
                invalid_count
            ])

    output_path = BASE_DIR / "results" / "sensors_problems.csv"

    np.savetxt(
        output_path,
        results,
        delimiter=",",
        fmt="%d",
        header="sector_index,nan_count,too_low_count,too_high_count,invalid_count",
        comments=""
    )

    print("-" * 60)
    print("Sensor problem analysis")
    print("-" * 60)
    print(f"Number of analysed sectors: {len(results)}")
    print(f"Results saved to: {output_path.name}")
    print("-" * 60)


if __name__ == "__main__":
    sectors = create_sectors(load_data())
    analyze_problems(sectors)