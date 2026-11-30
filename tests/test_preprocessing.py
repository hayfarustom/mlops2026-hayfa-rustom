from pathlib import Path

import pandas as pd

from rental_pricing.preprocessing import Preprocessing


def test_preprocessing():
    sample_path = Path(__file__).parent / "data" / "sample_listings.csv"
    data = pd.read_csv(sample_path)

    result = Preprocessing().run(data)

    assert len(result) == 2

    assert result.loc[0, "room"] == "entire home/apt"
    assert result.loc[1, "room"] == "private room"

    assert result.loc[0, "property"] == "entire rental unit"
    assert result.loc[1, "property"] == "entire guesthouse"

    assert result.loc[0, "guests"] == 2
    assert pd.isna(result.loc[1, "guests"])
    assert pd.isna(result.loc[1, "bedrooms"])

    print("Preprocessing test PASSED")


if __name__ == "__main__":
    test_preprocessing()
