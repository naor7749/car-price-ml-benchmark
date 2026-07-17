import numpy as np
import pandas as pd

from src.features import prepare_features


def test_prepare_features_removes_identifiers_and_parses_text_fields() -> None:
    raw = pd.DataFrame(
        {
            "Year": [2022],
            "MPG": ["19-26"],
            "Engine": ["3.5L V6 24V GDI SOHC"],
            "Transmission": ["9-Speed Automatic"],
            "VIN": ["example-vin"],
            "Stock_#": ["example-stock"],
            "Seller_Type": ["Dealer"],
        }
    )

    result = prepare_features(raw)

    assert "VIN" not in result.columns
    assert "Stock_#" not in result.columns
    assert "Seller_Type" not in result.columns
    assert result.loc[0, "City_MPG"] == 19
    assert result.loc[0, "Highway_MPG"] == 26
    assert result.loc[0, "Engine_Displacement_L"] == 3.5
    assert result.loc[0, "Cylinders"] == 6
    assert result.loc[0, "Transmission_Speeds"] == 9
    assert result.loc[0, "Vehicle_Age"] == 2


def test_prepare_features_handles_missing_tokens() -> None:
    raw = pd.DataFrame({"Year": [2023], "Interior_Color": ["–"]})
    result = prepare_features(raw)
    assert np.isnan(result.loc[0, "Interior_Color"])
