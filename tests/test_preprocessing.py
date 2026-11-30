import pandas as pd

from rental_pricing.preprocessing import Preprocessing


def test_preprocessing():
    data = pd.DataFrame({
        "room": [" Entire Home ", "PRIVATE ROOM"],
        "property": ["Entire Rental", "Entire Guest"],
        "guests": [2, -1],
        "bedrooms": [1, -2],
        "beds": [1, 0],
    })

    result = Preprocessing().run(data)

    assert result.loc[0, "room"] == "entire home/apt"
    assert result.loc[1, "room"] == "private room"

    assert result.loc[0, "property"] == "entire rental unit"
    assert result.loc[1, "property"] == "entire guesthouse"

    assert result.loc[0, "guests"] == 2
    assert pd.isna(result.loc[1, "guests"])
    assert pd.isna(result.loc[1, "bedrooms"])

    assert len(result) == 2


if __name__ == "__main__":
    test_preprocessing()
    print("Preprocessing test PASSED")
