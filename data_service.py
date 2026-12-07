import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data_files" / "sensors.csv"


def load_data() -> np.ndarray:
    data = np.loadtxt(
        DATA_FILE,
        delimiter=",",
        dtype=np.float64
    )

    if data.shape != (120, 140):
        raise ValueError(f"Invalid data shape: {data.shape}")

    return data


def create_sectors(data: np.ndarray) -> np.ndarray:
    return data.reshape(12, 10, 14, 10).transpose(0, 2, 1, 3)


if __name__ == "__main__":
    data = load_data()
    sectors = create_sectors(data)

    print("-" * 60)
    print("Sensor data")
    print("-" * 60)
    print(f"Shape: {data.shape}")
    print(f"Data type: {data.dtype}")
    print(f"Number of sensors: {data.size}")

    print("-" * 60)
    print("Sector data")
    print("-" * 60)
    print(f"Shape: {sectors.shape}")
    print(f"Data type: {sectors.dtype}")
    print(f"Number of sectors: {sectors.shape[0] * sectors.shape[1]}")
    print(f"Sensors per sector: {sectors.shape[2] * sectors.shape[3]}")
    print(f"Shared memory: {np.shares_memory(data, sectors)}")
    print("-" * 60)