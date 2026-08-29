import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Predictive Analytics Dashboard", page_icon="📈", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/historical_sales.csv", parse_dates=["Date"]).sort_values("Date")

@st.cache_resource
def train(df):
    d=df.copy()
    d["TimeIndex"]=np.arange(len(d))
    d["Month"]=d.Date.dt.month
    d["MonthSin"]=np.sin(2*np.pi*d.Month/12)
    d["MonthCos"]=np.cos(2*np.pi*d.Month/12)
    features=["TimeIndex","MonthSin","MonthCos"]
    split=int(len(d)*0.8)
    model=LinearRegression().fit(d.loc[:split-1,features],d.loc[:split-1,"Sales"])
    pred=model.predict(d.loc[split:,features])
    metrics={"MAE":mean_absolute_error(d.loc[split:,"Sales"],pred),"RMSE":np.sqrt(mean_squared_error(d.loc[split:,"Sales"],pred)),"R2":r2_score(d.loc[split:,"Sales"],pred)}
    return d,model,features,split,pred,metrics

df=load_data()
d,model,features,split,test_pred,metrics=train(df)

st.title("📈 Predictive Analytics Using Historical Data")
st.caption("Monthly sales forecasting using Linear Regression with trend and seasonal features")

a,b,c,dcol=st.columns(4)
a.metric("Historical months",len(df))
b.metric("Average sales",f"₹{df.Sales.mean():,.0f}")
c.metric("Test MAE",f"₹{metrics['MAE']:,.0f}")
dcol.metric("Test R²",f"{metrics['R2']:.2f}")

t1,t2,t3=st.tabs(["Trend & Prediction","Model Evaluation","Future Forecast"])

with t1:
    st.subheader("Historical sales trend")
    fig,ax=plt.subplots()
    ax.plot(df.Date,df.Sales,marker="o",markersize=3,label="Actual Sales")
    ax.plot(df.Date,model.predict(d[features]),label="Model Fit")
    ax.set_xlabel("Date"); ax.set_ylabel("Sales (₹)"); ax.legend(); fig.autofmt_xdate()
    st.pyplot(fig)
    st.dataframe(df.tail(12),use_container_width=True)

with t2:
    st.subheader("Actual vs predicted test period")
    dates_test=df.Date.iloc[split:]
    fig,ax=plt.subplots()
    ax.plot(dates_test,df.Sales.iloc[split:],marker="o",label="Actual")
    ax.plot(dates_test,test_pred,marker="o",label="Predicted")
    ax.set_xlabel("Date"); ax.set_ylabel("Sales (₹)"); ax.legend(); fig.autofmt_xdate()
    st.pyplot(fig)
    st.dataframe(pd.DataFrame({"Metric":["MAE","RMSE","R²"],"Value":[metrics["MAE"],metrics["RMSE"],metrics["R2"]]}),hide_index=True,use_container_width=True)

with t3:
    months=st.slider("Months to forecast",1,24,12)
    last=df.Date.max()
    future_dates=pd.date_range(last+pd.offsets.MonthBegin(1),periods=months,freq="MS")
    f=pd.DataFrame({"Date":future_dates})
    f["TimeIndex"]=np.arange(len(df),len(df)+months)
    f["Month"]=f.Date.dt.month
    f["MonthSin"]=np.sin(2*np.pi*f.Month/12); f["MonthCos"]=np.cos(2*np.pi*f.Month/12)
    f["PredictedSales"]=model.predict(f[features]).clip(min=0).round(2)
    fig,ax=plt.subplots()
    ax.plot(df.Date,df.Sales,label="Historical")
    ax.plot(f.Date,f.PredictedSales,marker="o",label="Forecast")
    ax.axvline(last,linestyle="--",label="Forecast start")
    ax.set_xlabel("Date"); ax.set_ylabel("Sales (₹)"); ax.legend(); fig.autofmt_xdate()
    st.pyplot(fig)
    st.dataframe(f[["Date","PredictedSales"]],hide_index=True,use_container_width=True)
    st.download_button("Download forecast CSV",f[["Date","PredictedSales"]].to_csv(index=False),"sales_forecast.csv","text/csv")
