import pandas as pd

def load_and_clean(path):
    """
    Loads accidents.csv, coerces MAX_SEV, maps to binary injury_flag,
    drops any missing, and returns X, y.
    """
    df = pd.read_csv(path)

    # Map severity and drop bad rows
    sev_map = {'no-injury': 0, 'non-fatal': 1, 'fatal': 2}
    df['MAX_SEV_NUM'] = df['MAX_SEV'].map(sev_map)
    df = df.dropna(subset=['MAX_SEV_NUM'])

    # Binary target: injury vs no-injury
    df['injury_flag'] = (df['MAX_SEV_NUM'] > 0).astype(int)

    # Features
    feature_cols = [
        'RushHour','WRK_ZONE','WKDY','INT_HWY',
        'LGTCON_day','LEVEL','SPD_LIM','SUR_COND_dry',
        'TRAF_two_way','WEATHER_adverse'
    ]
    X = df[feature_cols]
    y = df['injury_flag']
    return X, y
