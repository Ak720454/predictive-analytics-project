import pandas as pd, numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
df=pd.read_csv("data/historical_sales.csv",parse_dates=["Date"]).sort_values("Date")
df["TimeIndex"]=np.arange(len(df)); df["Month"]=df.Date.dt.month
df["MonthSin"]=np.sin(2*np.pi*df.Month/12); df["MonthCos"]=np.cos(2*np.pi*df.Month/12)
features=["TimeIndex","MonthSin","MonthCos"]; split=int(len(df)*.8)
m=LinearRegression().fit(df.loc[:split-1,features],df.loc[:split-1,"Sales"])
p=m.predict(df.loc[split:,features])
print("MAE:",mean_absolute_error(df.loc[split:,"Sales"],p))
print("RMSE:",np.sqrt(mean_squared_error(df.loc[split:,"Sales"],p)))
print("R2:",r2_score(df.loc[split:,"Sales"],p))
