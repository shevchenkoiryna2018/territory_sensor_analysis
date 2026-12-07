import numpy as np
from data_service import BASE_DIR, load_data, create_sectors
from cleaner import clean_all_sectors


def analyze_sector(sector: np.ndarray, sector_number: int) -> list:
    min_temperature = np.nanmin(sector)
    max_temperature = np.nanmax(sector)
    mean_temperature = np.nanmean(sector)
    median_temperature = np.nanmedian(sector)
    temperature_range = max_temperature - min_temperature

    return [
        sector_number,
        min_temperature,
        max_temperature,
        mean_temperature,
        median_temperature,
        temperature_range,
    ]


def process_data_sectors(all_sectors: np.ndarray) -> None:
    results = []

    for row in range(all_sectors.shape[0]):
        for col in range(all_sectors.shape[1]):
            sector = all_sectors[row, col]
            sector_index = row * all_sectors.shape[1] + col

            results.append(analyze_sector(sector, sector_index))

    output_path = BASE_DIR / "results" / "sensors_analysis.csv"

    np.savetxt(
        output_path,
        results,
        delimiter=",",
        fmt=["%d", "%.2f", "%.2f", "%.2f", "%.2f", "%.2f"],
        header="sector_index,min_temperature,max_temperature,"
               "mean_temperature,median_temperature,temperature_range",
        comments=""
    )

    print("-" * 60)
    print("Sensor data analysis")
    print("-" * 60)
    print(f"Number of analysed sectors: {len(results)}")
    print(f"Results saved to: {output_path.name}")
    print("-" * 60)


if __name__ == "__main__":
    sectors = create_sectors(load_data())

    clean_all_sectors(sectors)

    print("-" * 60)
    print("Sensor data cleaning")
    print("-" * 60)
    print("All sectors cleaned successfully")
    print(f"Number of processed sectors: {sectors.shape[0] * sectors.shape[1]}")
    print(f"Number of remaining NaN values: {np.isnan(sectors).sum()}")

    process_data_sectors(sectors)
