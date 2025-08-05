import pandas as pd
import pytest

from src.data_loader import load_and_clean

def test_data_loader(tmp_path):
    # small sample
    csv = tmp_path / "test.csv"
    csv.write_text(
        "RushHour,WRK_ZONE,WKDY,INT_HWY,LGTCON_day,LEVEL,SPD_LIM,SUR_COND_dry,TRAF_two_way,WEATHER_adverse,MAX_SEV\n"
        "1,0,2,0,1,1,35,0,1,0,no-injury\n"
        "0,1,3,1,0,0,55,1,0,1,non-fatal\n"
        "1,0,4,0,1,1,45,0,1,0,fatal\n"
        "1,0,4,0,1,1,NA,0,1,0,other\n"  # will be dropped
    )
    X, y = load_and_clean(str(csv))
    # no missing in X
    assert X.isnull().sum().sum() == 0
    # y only 3 rows (4th dropped)
    assert len(y) == 3
