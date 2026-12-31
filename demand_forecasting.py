"""Forecast next-day unit demand for a retailer; time-ordered backtesting."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from common import SEED

TITLE = "Demand forecasting — retail replenishment"

def make_data():
    r=np.random.default_rng(SEED); days=pd.date_range("2023-01-01",periods=730)
    df=pd.DataFrame({"date":days}); t=np.arange(len(df))
    df["promotion"]=(r.random(len(df))<.12).astype(int)
    df["weekday"]=df.date.dt.dayofweek
    df["units"]=np.maximum(0,np.rint(105+.04*t+18*np.sin(2*np.pi*t/7)+
                        22*np.sin(2*np.pi*t/365)+28*df.promotion+r.normal(0,9,len(df)))).astype(int)
    for lag in (1,7,14,28):df[f"lag_{lag}"]=df.units.shift(lag)
    df["rolling_7"]=df.units.shift(1).rolling(7).mean()
    return df.dropna().reset_index(drop=True)

def run(use_llm=False):
    df=make_data(); features=["promotion","weekday","lag_1","lag_7","lag_14","lag_28","rolling_7"]
    split=len(df)-84; train=df.iloc[:split]; test=df.iloc[split:]
    model=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,random_state=SEED).fit(train[features],train.units)
    pred=np.maximum(0,model.predict(test[features])); baseline=test.lag_7.to_numpy()
    mae=mean_absolute_error(test.units,pred); base=mean_absolute_error(test.units,baseline)
    res=test[["date","units"]].copy(); res.date=res.date.dt.strftime("%Y-%m-%d");res["forecast"]=np.rint(pred).astype(int)
    return {"project":TITLE,"data":"Synthetic daily demand. Promotions are assumed known one day ahead.",
            "evaluation":{"one_day_ahead_mae_units":mae,"seasonal_naive_mae_units":base,"relative_mae_change_percent":100*(base-mae)/base,
                          "wape_percent":100*sum(abs(test.units-pred))/sum(test.units),"test_days":len(test)},
            "split":"Chronological; final 84 days, rolling one-day predictions using only previously observed actuals.",
            "example_forecast":res.tail(7).to_dict("records"),
            "decision":"Use one-day forecasts as a replenishment input; longer-horizon forecasts require recursive backtesting."}
