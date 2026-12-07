import numpy as np
from data_service import BASE_DIR, load_data, create_sectors
from cleaner import clean_all_sectors


def analyze_all_sectors(all_sectors: np.ndarray) -> None:
    sector_means = np.nanmean(all_sectors, axis=(2, 3)).reshape(-1)
    territory_mean = np.nanmean(all_sectors)

    sorted_indices = np.argsort(sector_means)

    coldest_indices = sorted_indices[:10]
    warmest_indices = sorted_indices[-10:][::-1]

    differences = np.abs(sector_means - territory_mean)
    closest_indices = np.argsort(differences)[:30]

    results = []

    for sector_index in coldest_indices:
        results.append([sector_index, "coldest"])

    for sector_index in warmest_indices:
        results.append([sector_index, "warmest"])

    for sector_index in closest_indices:
        results.append([sector_index, "closest_to_mean"])

    output_path = BASE_DIR / "results" / "all_sectors.csv"

    np.savetxt(
        output_path,
        results,
        delimiter=",",
        fmt="%s",
        header="sector_index,category",
        comments="",
    )

    print("-" * 60)
    print("All sectors analysis")
    print("-" * 60)
    print(f"Number of analysed sectors: {sector_means.size}")
    print(f"Mean territory temperature: {territory_mean:.2f} °C")
    print(f"Number of coldest sectors: {len(coldest_indices)}")
    print(f"Number of warmest sectors: {len(warmest_indices)}")
    print(f"Number of sectors closest to mean: {len(closest_indices)}")
    print(f"Results saved to: {output_path.name}")
    print("-" * 60)


if __name__ == "__main__":
    sectors = create_sectors(load_data())

    clean_all_sectors(sectors)

    analyze_all_sectors(sectors)